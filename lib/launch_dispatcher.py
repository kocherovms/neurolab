import os
import sys
import io
import json
import time
from enum import IntEnum, auto
import dataclasses
from dataclasses import dataclass
import subprocess
import tempfile
import secrets
import string

import pika
import boto3
import botocore

import lang_utils as lu
from logging_utils import *

RMQ_DEFAULT_CONNECTION_URL = 'amqp://guest:guest@rabbitmq:5672/%2F'
RMQ_LAUNCH_REQUESTS_QUEUE_NAME = 'launch_requests'
RMQ_RUNNERS_INFO_QUEUE_NAME = 'runners_info'
RMQ_CTL_QUEUE_NAME = 'launch_dispatcher_ctl'
RMQ_MAGIC_REPLY_QUEUE_NAME = 'amq.rabbitmq.reply-to'
DOCKER_REGISTRY = os.environ.get('DOCKER_REGISTRY', 'cr.selcloud.ru/neurolab')
SCRIPT_BASE_IMAGE = os.environ.get('SCRIPT_BASE_IMAGE', 'cr.selcloud.ru/neurolab/neurolab_source:latest')

class LaunchRequest:
    def __init__(self, rmq_connection_url):
        connection_parameters = pika.URLParameters(rmq_connection_url)
        self.connection = pika.BlockingConnection(connection_parameters)
        self.channel = self.connection.channel()
        self.channel.basic_consume(
            queue=RMQ_MAGIC_REPLY_QUEUE_NAME, 
            on_message_callback=self.on_reply, 
            auto_ack=True
        )
        self.result_headers = None
        self.result_body = None

    def __call__(self, request):
        self.result_headers = None
        self.result_body = None
        properties = pika.spec.BasicProperties(
            reply_to=RMQ_MAGIC_REPLY_QUEUE_NAME, 
            delivery_mode=pika.DeliveryMode.Persistent
        )
        self.channel.basic_publish(
            exchange='', 
            routing_key=RMQ_LAUNCH_REQUESTS_QUEUE_NAME, 
            body=json.dumps(request).encode(),
            properties=properties
        )
        self.channel.start_consuming()
        result_headers = self.result_headers
        result_body = self.result_body
        self.result_headers = None
        self.result_body = None
        return result_headers, result_body

    def on_reply(self, ch, method, properties, body):
        Logging.get().debug(f'on_reply: {method=}, {properties=}, len(body)={len(body)}')
        self.result_headers = properties.headers
        self.result_body = body
        self.channel.close()

    @staticmethod
    def run(request, rmq_connection_url=RMQ_DEFAULT_CONNECTION_URL):
        client = LaunchRequest(rmq_connection_url)
        return client(request)

class RunnersInfo:
    def __init__(self, rmq_connection_url):
        connection_parameters = pika.URLParameters(rmq_connection_url)
        self.connection = pika.BlockingConnection(connection_parameters)
        self.channel = self.connection.channel()
        self.channel.basic_consume(
            queue=RMQ_MAGIC_REPLY_QUEUE_NAME, 
            on_message_callback=self.on_reply, 
            auto_ack=True
        )
        self.result_body = None

    def __call__(self):
        self.result_body = None
        properties = pika.spec.BasicProperties(
            reply_to=RMQ_MAGIC_REPLY_QUEUE_NAME, 
            delivery_mode=pika.DeliveryMode.Persistent
        )
        self.channel.basic_publish(
            exchange='', 
            routing_key=RMQ_RUNNERS_INFO_QUEUE_NAME, 
            body=b'',
            properties=properties
        )
        self.channel.start_consuming()
        result_body = self.result_body
        self.result_body = None
        return json.loads(result_body.decode())

    def on_reply(self, ch, method, properties, body):
        Logging.get().debug(f'on_reply: {method=}, {properties=}, len(body)={len(body)}')
        self.result_headers = properties.headers
        self.result_body = body
        self.channel.close()

    @staticmethod
    def get(rmq_connection_url=RMQ_DEFAULT_CONNECTION_URL):
        return RunnersInfo(rmq_connection_url)()
    
@dataclass(slots=True)
class LaunchRunner:
    id: str = None # unique ID across all hosts
    host: str= None
    name: str = None
    appeared_at: object = None
    eol_time: object = None # computed end of life time, extended by heartbeat
    launch_id: str = None # None - runner is idle, otherwise - it executes given launch
    launch_duration: int = None # how long launch is being run (seconds)
    launch_container_name: str = None # which container is currently being run by runner
    abort_launch_id: str = None # id of launch to abort
    is_paused: bool = False # if True, dispatcher does not assign new launches to this runner

class LaunchStatus(IntEnum):
    PENDING = auto()
    RUNNING = auto()
    COMPLETE = auto()

@dataclass(slots=True)
class Launch:
    id: str = None
    created_at: object = None
    reply_to: str = None
    status: object = None
    request: object = None

class LaunchDispatcher:
    def __init__(self, rmq_connection_url, s3_endpoint_url, s3_bucket_name, s3_key_prefix, launches_fname, eol_duration):
        self.rmq_connection_parameters = pika.URLParameters(rmq_connection_url)
        self.rmq_connection = pika.BlockingConnection(self.rmq_connection_parameters)
        self.rmq_connection.call_later(delay=1, callback=self.on_idle)
        self.rmq_channel = self.rmq_connection.channel()
        self.rmq_channel.queue_declare(
            queue=RMQ_LAUNCH_REQUESTS_QUEUE_NAME,
            durable=True,
            arguments={'x-single-active-consumer': True},
        )
        self.rmq_channel.queue_declare(
            queue=RMQ_RUNNERS_INFO_QUEUE_NAME,
            durable=True,
            arguments={'x-single-active-consumer': True},
        )
        self.rmq_channel.queue_declare(
            queue=RMQ_CTL_QUEUE_NAME,
            durable=True,
            arguments={'x-single-active-consumer': True},
        )

        self.s3 = boto3.client('s3', endpoint_url=s3_endpoint_url)
        self.s3_bucket_name = s3_bucket_name
        self.s3_key_prefix = s3_key_prefix

        # Runners management
        self.runners = {}  # runner_id -> LaunchRunner
        self.eol_duration = eol_duration
        
        self.launches = {}
        self.launches_fname = launches_fname

        if self.launches_fname is not None and os.path.exists(self.launches_fname):
            Logging.get().debug(f'Loading launches from "{self.launches_fname}"')
            
            with open(self.launches_fname, 'r') as f:
                loaded = json.load(f)
                self.launches.update(dict(map(lambda kv: (kv[0], Launch(**kv[1])), loaded.items())))

                for k, v in self.launches.items():
                    Logging.get().debug(f'Loaded launch "{k}": {v}')
                
                Logging.get().info(f'Loaded {len(self.launches)} launches')

    def run(self):
        self.rmq_channel.basic_qos(prefetch_count=1) # max 1 unacked message, i.e. serial processing
        self.rmq_channel.basic_consume(
            queue=RMQ_LAUNCH_REQUESTS_QUEUE_NAME, 
            on_message_callback=self.on_launch_request, 
            auto_ack=False,
        )
        self.rmq_channel.basic_consume(
            queue=RMQ_RUNNERS_INFO_QUEUE_NAME, 
            on_message_callback=self.on_runners_info, 
            auto_ack=False,
        )
        self.rmq_channel.basic_consume(
            queue=RMQ_CTL_QUEUE_NAME,
            on_message_callback=self.on_ctl_request,
            auto_ack=False,
        )
        self.rmq_channel.start_consuming()

    def on_idle(self):
        # Code below is poor for consistency: external calls to s3 may fall leaving internal structures disordered.
        # Better approach is to use some transactional storage for internal structures. But this requires refactoring which is 
        # worth only if such failures will hurt frequently
        # Logging.get().debug(f'on_idle')
        my_time = time.time()
        is_launches_dirty = False
        resurrections = []

        try:
            # Update state of runners - find out which are alive/dead
            response = self.s3.list_objects_v2(Bucket=self.s3_bucket_name, Prefix=f'{self.s3_key_prefix}/heartbeats')
    
            for obj in response.get('Contents', []):
                running_launch_id = None
                running_launch_duration = None
                running_launch_container_name = None
                
                key = obj['Key']
                Logging.get().debug(f'Processing heartbeat "{key}"')
                key_payload = os.path.basename(key)
                sep_index = key_payload.find('_')
    
                if sep_index == -1:
                    heartbeat_time = lu.from_str(int, key_payload, 0)
                else:
                    assert sep_index > 0, sep_index
                    heartbeat_time = lu.from_str(int, key_payload[:sep_index], 0)
                    heartbeat_launch_info = key_payload[sep_index+1:].split('|')
                    running_launch_id = heartbeat_launch_info[0]

                    if len(heartbeat_launch_info) > 1:
                        running_launch_duration = lu.from_str(int, heartbeat_launch_info[1], 0)

                    if len(heartbeat_launch_info) > 2:
                        running_launch_container_name = heartbeat_launch_info[2]

                runner_id = os.path.basename(os.path.dirname(key))
                assert len(runner_id) > 0

                if not runner_id in self.runners:
                    # New runner
                    head = self.s3.head_object(Bucket=self.s3_bucket_name, Key=key)
                    metadata = head.get('Metadata', {})
                    eol_time = heartbeat_time + self.eol_duration
    
                    if eol_time > my_time:
                        self.runners[runner_id] = LaunchRunner(
                            id=runner_id,
                            host=metadata.get('host', '?'),
                            name=metadata.get('name', '?'),
                            appeared_at=my_time,
                            eol_time=eol_time,
                            launch_id=running_launch_id,
                            launch_duration=running_launch_duration,
                            launch_container_name=running_launch_container_name,
                        )
                        Logging.get().info(f'New runner "{runner_id}" with {lu.when(running_launch_id, f'running launch "{running_launch_id}" ({running_launch_duration}s)', 'no running launch')}')

                        if running_launch_id is not None:
                            resurrections.append((runner_id, running_launch_id))
                    else:
                        Logging.get().debug(f'Ignoring stale heartbeat for "{runner_id}": {eol_time=}, {my_time=}, delta={my_time - eol_time}')
                else:
                    # Update runner
                    runner = self.runners[runner_id]
                    runner.eol_time = heartbeat_time + self.eol_duration
                    runner.launch_duration = running_launch_duration
                    runner.launch_container_name = running_launch_container_name

                    if runner.abort_launch_id is not None and running_launch_id is None:
                        Logging.get().info(f'Runner "{runner_id}" is free after abort of a launch "{runner.abort_launch_id}"')
                        runner.launch_id = None
                        runner.launch_duration = None
                        runner.launch_container_name = None
                        runner.abort_launch_id = None

                self.delete_s3_object_with_retries(key)

            # Deal with runners which popped out with already running launch. This might happen when due to some problem (pause, network issues)
            # a heartbeat from this runner was not processed in time
            for runner_id, launch_id in resurrections:
                runner = self.runners[runner_id]
                assert runner.launch_id == launch_id
                launch = self.launches.get(launch_id)
                
                if launch is not None:
                    if launch.status == LaunchStatus.RUNNING:
                        concurrent_runners = list(filter(lambda r: r.launch_id == launch_id and r.id != runner_id, self.runners.values()))
                        
                        if concurrent_runners:
                            # We have a situation when launch was redispatched to another runner. 
                            # In other words right now several runners run the same launch!!!
                            runner_ids = [runner_id]
                            runner_ids.extend(r.id for r in concurrent_runners)
                            Logging.get().warn(f'Launch "{launch_id}" is run by multiple runners: {', '.join(runner_ids)}')
                        else:
                            # Strange. Launch is running but no other runners exist. Seems runner_id is the only runner
                            Logging.get().warn(f'Launch "{launch_id}" continues to run on "{runner_id}"')
                    elif launch.status == LaunchStatus.PENDING:
                        # Normal situation. Launch is pending but true runner is back
                        launch.status = LaunchStatus.RUNNING
                        Logging.get().info(f'Launch "{launch_id}" is assigned back to run on "{runner_id}"')
                    else:
                        Logging.get().warn(f'Launch "{launch_id}" has status={launch.status.name}, do not know how to settle inconsistency for "{runner_id}"')
                else:
                    # Do not know what to do with this launch (we have no one waiting on another side of RabbitMQ to send results to). Let the run finish on its own
                    Logging.get().warn(f'Launch "{launch_id}" is orphaned, let it finishes on its own on "{runner_id}"')
    
            # Recyle dead runners
            dead_runner_ids = []
            
            for runner_id, runner in self.runners.items():
                eol_time = self.runners[runner_id].eol_time
                
                if eol_time < my_time:
                    Logging.get().info(f'Runner "{runner_id}" is dead: {eol_time=}, {my_time=}, delta={my_time - eol_time}')
                    dead_runner_ids.append(runner_id)
    
            # Move back launches from dead runners
            for runner_id in dead_runner_ids:
                runner = self.runners[runner_id]
                del self.runners[runner_id]
                assert not runner_id in self.runners
    
                if runner.launch_id is not None:
                    launch_id = runner.launch_id
                    
                    if not launch_id in self.launches:
                        Logging.get().warn(f'Dead runner "{runner_id}" refers to unknown launch "{launch_id}"')
                    else:
                        launch = self.launches[launch_id]
                        
                        if launch.status != LaunchStatus.RUNNING:
                            Logging.get().warn(f'Inconsistency: launch "{launch_id}" assigned for dead runner "{runner_id}" has status={launch.status.name} which is not RUNNING!')
    
                        launch.status = LaunchStatus.PENDING
                        is_launches_dirty = True
                        Logging.get().info(f'Launch "{launch_id}" brought back to PENDING status from dead runner "{runner_id}"')

            # Get rid of multiple runs of the same launch
            for launch in filter(lambda l: l.status == LaunchStatus.RUNNING, self.launches.values()):
                concurrent_runners = list(filter(lambda r: r.launch_id == launch.id and r.abort_launch_id != launch.id, self.runners.values()))

                if len(concurrent_runners) > 1:
                    # We have multiple runners of the same launch!
                    # lu.coalesce is a workaround for a following bug: 
                    # - no heartbeat from launch_runner A with running launch -> launch is moved to PENDING
                    # - launch runner A with already running launch returns
                    # - delete_s3_object_with_retries fails, leaving launch in PENDING but with assigned to launch_runner A
                    # - launch is assigned to launch_runner B
                    # - another heartbeat from launch_runner C is received
                    # - we discover that there are two launches running on launch_runner A and B and settle here with two launch_runners where B has launch_duration=None
                    concurrent_runners.sort(key=lambda r: -lu.coalesce(r.launch_duration, 0)) 
                    
                    for abort_runner in concurrent_runners[1:]: # filter out the most long running launch, send abort requests to all remaining
                        if abort_runner.abort_launch_id != launch.id:
                            self.s3.put_object(
                                Key=f'{self.s3_key_prefix}/abort_launches/{abort_runner.id}/{launch.id}',
                                Bucket=self.s3_bucket_name,
                                Body=b'',
                            )
                            abort_runner.abort_launch_id = launch.id
                            Logging.get().info(f'Abort of launch "{launch.id}" ({abort_runner.launch_duration}s) requested for runner "{abort_runner.id}"')
                            
            # Collect launch results
            response = self.s3.list_objects_v2(Bucket=self.s3_bucket_name, Prefix=f'{self.s3_key_prefix}/complete_launches')
    
            for obj in response.get('Contents', []):
                key = obj['Key']
                launch_id = os.path.basename(key)
                runner_id = os.path.basename(os.path.dirname(key))
                Logging.get().info(f'Processing complete launch "{launch_id}" from runner "{runner_id}"')
                launch_result = self.s3.get_object(Bucket=self.s3_bucket_name, Key=key)
                launch_result_metadata = launch_result['Metadata']
                Logging.get().debug(f'{launch_result_metadata=}')
                launch_result_body = launch_result['Body'].read()
                Logging.get().info(f'Launch result size={len(launch_result_body)}, {type(launch_result_body)=}')
    
                if not runner_id in self.runners:
                    Logging.get().warn(f'Unknown runner "{runner_id}", do not know which runner to mark free')
                else:
                    self.runners[runner_id].launch_id = None
                    self.runners[runner_id].launch_duration = None
                    self.runners[runner_id].launch_container_name = None
                    self.runners[runner_id].abort_launch_id = None
                    Logging.get().info(f'Runner "{runner_id}" is marked free')
    
                if not launch_id in self.launches:
                    Logging.get().warn(f'Unknown launch "{launch_id}", do not know where to return result')
                else:
                    launch = self.launches[launch_id]
    
                    if launch.status != LaunchStatus.RUNNING:
                        Logging.get().warn(f'Launch "{launch_id}" has status={launch.status.name} which is not RUNNING. Inconsistency!')
                    
                    properties = pika.spec.BasicProperties(
                        delivery_mode=pika.DeliveryMode.Persistent,
                        headers=dict(
                            is_ok=launch_result_metadata['is_ok'] == str(True),
                            error_message=launch_result_metadata.get('error_message', None),
                            error_code=lu.when(launch_result_metadata.get('error_code'), lambda: int(launch_result_metadata['error_code']), None),
                            runner_id=launch_result_metadata.get('runner_id', launch_result_metadata.get('runner_name')),
                        ),
                    )
                    self.rmq_channel.basic_publish(
                        exchange='', 
                        routing_key=launch.reply_to, 
                        body=launch_result_body,
                        properties=properties,
                    )
    
                    Logging.get().info(f'Launch results sent to {launch.reply_to}')
                    del self.launches[launch_id]
                    not launch_id in self.launches
                    is_launches_dirty = True

                self.delete_s3_object_with_retries(key)
    
            # Dispatch pending launches to runners
            free_runner_ids = set(map(lambda kv: kv[0], filter(lambda kv: kv[1].launch_id is None and not kv[1].is_paused, self.runners.items())))
            busy_runners_count = len(self.runners) - len(free_runner_ids)
            pending_launches = list(filter(lambda kv: kv[1].status == LaunchStatus.PENDING, self.launches.items()))
            running_launches_count = len(self.launches) - len(pending_launches)
            Logging.get().debug(f'Runners (total=idle+busy): {len(self.runners)}={len(free_runner_ids)}+{busy_runners_count}. ' + 
                                f'Launches (total=pend+run): {len(self.launches)}={len(pending_launches)}+{running_launches_count}')
    
            if free_runner_ids:
                for launch_id, launch in pending_launches:
                    free_runner_id = free_runner_ids.pop()
                    free_runner = self.runners[free_runner_id]
                    free_runner.launch_id = launch_id
                    free_runner.launch_duration = None
                    free_runner.launch_container_name = None
                    free_runner.abort_launch_id = None
                    self.s3.put_object(
                        Key=f'{self.s3_key_prefix}/pending_launches/{free_runner_id}/{launch_id}',
                        Bucket=self.s3_bucket_name,
                        Body=json.dumps(launch.request).encode(),
                    )
    
                    launch.status = LaunchStatus.RUNNING
                    is_launches_dirty = True
                    Logging.get().info(f'Launch "{launch_id}" dispatched to runner "{free_runner_id}"')
    
                    if not free_runner_ids:
                        break
    
            if is_launches_dirty:
                self.save_launches()
        except (botocore.exceptions.BotoCoreError, botocore.exceptions.ClientError) as e:
            Logging.get().error(f'Failed to process idle activities: {str(e)}')
        
        self.rmq_connection.call_later(delay=1, callback=self.on_idle)

    class BadLaunchRequest(Exception):
        pass
    
    def on_launch_request(self, ch, method, properties, body):
        Logging.get().debug(f'on_launch_request: method={method}, properties={properties}, len(body)={len(body)}')
        reply_to = properties.reply_to
        request = json.loads(body.decode())
        
        try:
            if 'script_name' in request:
                launch_image = os.path.join(DOCKER_REGISTRY, f'{request['script_name']}:{request.get('script_version', 'latest')}')
                script_code = request.get('script_code', '')
                
                if not script_code:
                    raise self.BadLaunchRequest('Script code is missing in request')
    
                try:
                    with tempfile.TemporaryDirectory() as build_dir:
                        with tempfile.NamedTemporaryFile(mode='wt', dir=build_dir, suffix='.Dockerfile') as dockerfile:
                            with open(os.path.join(build_dir, 'script.py'), 'w') as f:
                                f.write(script_code)

                            dockerfile_content = f'''
FROM {SCRIPT_BASE_IMAGE}
WORKDIR /script
COPY script.py .
ENTRYPOINT ["python3", "script.py"]
'''
                            with open(dockerfile.name, 'w') as f:
                                f.write(dockerfile_content)
                            
                            subprocess.run(
                                ['docker', 'buildx', 'build', '-f', dockerfile.name, '-t', launch_image, build_dir, '--no-cache'],
                                text=True,                # Handles input/output as strings instead of bytes
                                capture_output=False,     # Streams Docker's build output directly to your terminal
                                check=True                # Raises an exception if the command fails
                            )
                            Logging.get().info(f'Docker image "{launch_image}" built')

                            subprocess.run(
                                ['docker', 'push', launch_image],
                                text=True,                # Handles input/output as strings instead of bytes
                                capture_output=False,     # Streams Docker's build output directly to your terminal
                                check=True                # Raises an exception if the command fails
                            )
                            Logging.get().info(f'Docker image "{launch_image}" pushed')
    
                            request['launch_image'] = launch_image
                            request.pop('script_name', None)
                            request.pop('script_version', None)
                            request.pop('script_code', None)
                except Exception as e:
                    raise self.BadLaunchRequest(f'Failed to build and push docker image: {e}')
    
            if not 'launch_image' in request:
                raise self.BadLaunchRequest(f'"launch_image" is missing in request')

            id_alphabet = string.ascii_lowercase + string.digits
            launch_id_core = ''.join(secrets.choice(id_alphabet) for _ in range(10))
                
            launch = Launch(
                id=f'{os.path.basename(request['launch_image'])}_{launch_id_core}',
                created_at=time.time(),
                reply_to=reply_to,
                status=LaunchStatus.PENDING,
                request=request,
            )
            assert not launch.id in self.launches, launch.id
            self.launches[launch.id] = launch
            Logging.get().info(f'New launch requested: {dataclasses.asdict(launch)}')
            self.save_launches()
        except self.BadLaunchRequest as e:
            Logging.get().error(f'Failed to process launch request: {e}')
            self.rmq_channel.basic_publish(
                exchange='', 
                routing_key=reply_to, 
                body=json.dumps(dict(error_message=str(e))),
                properties=properties,
            )
            Logging.get().info(f'Launch results sent to {reply_to}')
        finally:
            ch.basic_ack(delivery_tag=method.delivery_tag)

    def on_runners_info(self, ch, method, properties, body):
        Logging.get().debug(f'on_runners_info: method={method}, properties={properties}, len(body)={len(body)}')
        reply_to = properties.reply_to

        idle_runners_count = sum(1 for r in self.runners.values() if r.launch_id is None and not r.is_paused)
        busy_runners_count = sum(1 for r in self.runners.values() if r.launch_id is not None)
        paused_runners_count = sum(1 for r in self.runners.values() if r.is_paused)
        runners_info = dict(
            total=len(self.runners),
            idle=idle_runners_count,
            busy=busy_runners_count,
            paused=paused_runners_count,
        )
        self.rmq_channel.basic_publish(
            exchange='', 
            routing_key=reply_to, 
            body=json.dumps(runners_info).encode(),
            properties=pika.spec.BasicProperties(delivery_mode=pika.DeliveryMode.Persistent),
        )
        
        ch.basic_ack(delivery_tag=method.delivery_tag)

    # ------------------------------------------------------------------ #
    # control plane (bin/launch_dispatcher_ctl.py)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _launch_status_name(status):
        try:
            return LaunchStatus(status).name
        except (TypeError, ValueError):
            return str(status)

    def _resolve_runner(self, selector):
        if selector is None or str(selector) == '':
            raise ValueError('runner id is required')
        
        selector = str(selector)
        
        if selector in self.runners:
            return self.runners[selector]
        
        matches = [r for r in self.runners.values() if r.id.startswith(selector)]
        
        if len(matches) == 1:
            return matches[0]
        
        if len(matches) > 1:
            ids = ', '.join(sorted(r.id for r in matches))
            raise ValueError(f'runner selector "{selector}" is ambiguous: {ids}')
        
        ids = ', '.join(sorted(self.runners))
        raise ValueError(f'runner not found: "{selector}" (active runner ids: {ids or "none"})')

    def _resolve_launch(self, selector):
        if selector is None or str(selector) == '':
            raise ValueError('launch id is required')
        
        selector = str(selector)
        
        if selector in self.launches:
            return self.launches[selector]
        
        matches = [l for l in self.launches.values() if l.id.startswith(selector)]
        
        if len(matches) == 1:
            return matches[0]
        
        if len(matches) > 1:
            ids = ', '.join(sorted(l.id for l in matches))
            raise ValueError(f'launch selector "{selector}" is ambiguous: {ids}')
        
        raise ValueError(f'launch not found: "{selector}"')

    def _s3_delete_object_quietly(self, key):
        try:
            self.s3.delete_object(Bucket=self.s3_bucket_name, Key=key)
        except (botocore.exceptions.BotoCoreError, botocore.exceptions.ClientError) as e:
            Logging.get().warn(f'Failed to delete S3 object "{key}": {e}')

    def _notify_launch_aborted(self, launch, runner_ids, reason):
        if not launch.reply_to:
            return
        
        properties = pika.spec.BasicProperties(
            delivery_mode=pika.DeliveryMode.Persistent,
            headers=dict(
                is_ok=False,
                error_message=reason,
                error_code=1,
                runner_id=runner_ids[0] if runner_ids else '',
            ),
        )
        self.rmq_channel.basic_publish(
            exchange='',
            routing_key=launch.reply_to,
            body=b'',
            properties=properties,
        )
        Logging.get().info(f'Abort notification for launch "{launch.id}" sent to {launch.reply_to}')

    def _send_abort_request(self, runner, launch_id):
        self.s3.put_object(
            Key=f'{self.s3_key_prefix}/abort_launches/{runner.id}/{launch_id}',
            Bucket=self.s3_bucket_name,
            Body=b'',
        )
        self._s3_delete_object_quietly(f'{self.s3_key_prefix}/pending_launches/{runner.id}/{launch_id}')
        runner.abort_launch_id = launch_id
        Logging.get().info(f'Abort of launch "{launch_id}" ({runner.launch_duration}s) requested for runner "{runner.id}" via ctl')

    def _abort_launch(self, launch_id, reason):
        launch = self.launches.get(launch_id)
        aborted_runners = []
        
        for runner in self.runners.values():
            if runner.launch_id == launch_id:
                self._send_abort_request(runner, launch_id)
                aborted_runners.append(runner.id)
        
        aborted_runners.sort()

        if launch is not None:
            self._notify_launch_aborted(launch, aborted_runners, reason)
            del self.launches[launch_id]
            self.save_launches()
            Logging.get().info(f'Launch "{launch_id}" dropped via ctl: {reason}')

        return dict(
            launch_id=launch_id,
            launch_dropped=launch is not None,
            runner_ids=aborted_runners,
        )

    def ctl_runner_ls(self):
        now = time.time()
        runners = [
            dataclasses.asdict(r)
            for r in sorted(self.runners.values(), key=lambda r: (r.host or '', r.name or '', r.id or ''))
        ]
        return dict(now=now, eol_duration=self.eol_duration, runners=runners)

    def _resolve_runner_or_all(self, selector):
        if selector is None or str(selector) == '':
            raise ValueError('runner id is required (use "all" to target all active runners)')
        
        selector = str(selector)
        
        if selector == 'all':
            return sorted(self.runners.values(), key=lambda r: r.id)
        
        return [self._resolve_runner(selector)]

    def _clear_paused_runner_queue(self, runner):
        """Drop queued launches for runner except its current one, back to PENDING."""
        current_launch_id = runner.launch_id
        prefix = f'{self.s3_key_prefix}/pending_launches/{runner.id}/'
        response = self.s3.list_objects_v2(Bucket=self.s3_bucket_name, Prefix=prefix)
        requeued = []
        
        for obj in response.get('Contents', []):
            key = obj['Key']
            launch_id = os.path.basename(key)
            
            if launch_id == current_launch_id:
                continue
            
            self._s3_delete_object_quietly(key)
            launch = self.launches.get(launch_id)
            
            if launch is not None and launch.status != LaunchStatus.PENDING:
                others = [
                    r for r in self.runners.values()
                    if r.id != runner.id and r.launch_id == launch_id
                ]
                if not others:
                    launch.status = LaunchStatus.PENDING
                    requeued.append(launch_id)
                    Logging.get().info(f'Launch "{launch_id}" brought back to PENDING from paused runner "{runner.id}" queue')
        
        if requeued:
            self.save_launches()
        
        return requeued

    def ctl_runner_pause(self, selector):
        runners = self._resolve_runner_or_all(selector)
        paused = []
        requeued = []
        
        for runner in runners:
            runner.is_paused = True
            paused.append(runner.id)
            requeued.extend(self._clear_paused_runner_queue(runner))
            Logging.get().info(f'Runner "{runner.id}" paused via ctl')
        
        return dict(
            runner_ids=paused,
            count=len(paused),
            requeued_launches=requeued,
        )

    def ctl_runner_unpause(self, selector):
        runners = self._resolve_runner_or_all(selector)
        unpaused = []
        
        for runner in runners:
            runner.is_paused = False
            unpaused.append(runner.id)
            Logging.get().info(f'Runner "{runner.id}" unpaused via ctl')
        
        return dict(
            runner_ids=unpaused,
            count=len(unpaused),
        )

    def ctl_runner_abort(self, selector):
        runner = self._resolve_runner(selector)
        launch_id = runner.launch_id
        
        if launch_id is None:
            raise ValueError(f'runner "{runner.id}" is idle; it is not executing a launch')
        
        info = self._abort_launch(
            launch_id,
            reason=f'Launch "{launch_id}" aborted via ctl (runner "{runner.id}")',
        )
        info['runner_id'] = runner.id
        info['host'] = runner.host
        info['name'] = runner.name
        return info

    def ctl_launch_ls(self):
        launches = []
        
        for launch in sorted(self.launches.values(), key=lambda l: l.id):
            matching = sorted(
                (r for r in self.runners.values() if r.launch_id == launch.id),
                key=lambda r: r.id,
            )
            durations = [r.launch_duration for r in matching if r.launch_duration is not None]
            container_names = [r.launch_container_name for r in matching if r.launch_container_name is not None]
            launches.append(dict(
                id=launch.id,
                created_at=launch.created_at,
                status=self._launch_status_name(launch.status),
                runners=[r.id for r in matching],
                launch_duration=max(durations) if durations else None,
                launch_container_name=container_names[0] if container_names else None,
                aborting=any(r.abort_launch_id == launch.id for r in matching),
                reply_to=launch.reply_to,
                request=launch.request,
            ))
        
        return dict(now=time.time(), launches=launches)

    def ctl_launch_abort(self, selector):
        launch = self._resolve_launch(selector)
        return self._abort_launch(
            launch.id,
            reason=f'Launch "{launch.id}" aborted via ctl',
        )

    def ctl_launch_clear(self):
        pending = sorted(
            (l for l in self.launches.values() if l.status == LaunchStatus.PENDING),
            key=lambda l: l.id,
        )
        cleared = []
        
        for launch in pending:
            self._notify_launch_aborted(launch, [], f'Launch "{launch.id}" cleared via ctl')
            del self.launches[launch.id]
            cleared.append(launch.id)
        
        if cleared:
            self.save_launches()
            Logging.get().info(f'Cleared {len(cleared)} pending launch(es) via ctl: {", ".join(cleared)}')
        
        return dict(cleared=cleared, count=len(cleared))

    def on_ctl_request(self, ch, method, properties, body):
        Logging.get().debug(f'on_ctl_request: method={method}, properties={properties}, len(body)={len(body)}')
        reply_to = properties.reply_to
        try:
            try:
                request = json.loads(body.decode()) if body else {}
            except Exception as e:
                raise ValueError(f'invalid JSON request: {e}')
            if not isinstance(request, dict):
                raise ValueError('ctl request must be a JSON object')

            cmd = request.get('cmd')
            if cmd == 'runner_ls':
                result = self.ctl_runner_ls()
            elif cmd == 'runner_pause':
                result = self.ctl_runner_pause(request.get('runner_id', request.get('name')))
            elif cmd == 'runner_unpause':
                result = self.ctl_runner_unpause(request.get('runner_id', request.get('name')))
            elif cmd == 'runner_abort':
                result = self.ctl_runner_abort(request.get('runner_id', request.get('name')))
            elif cmd == 'launch_ls':
                result = self.ctl_launch_ls()
            elif cmd == 'launch_abort':
                result = self.ctl_launch_abort(request.get('launch_id'))
            elif cmd == 'launch_clear':
                result = self.ctl_launch_clear()
            else:
                raise ValueError(f'unknown ctl command: {cmd!r}')
            response = dict(ok=True, **result)
        except Exception as e:
            Logging.get().error(f'Failed to process ctl request: {e}')
            response = dict(ok=False, error=str(e))

        try:
            if reply_to is not None:
                self.rmq_channel.basic_publish(
                    exchange='',
                    routing_key=reply_to,
                    body=json.dumps(response).encode(),
                    properties=pika.spec.BasicProperties(
                        delivery_mode=pika.DeliveryMode.Persistent,
                    ),
                )
                Logging.get().info(f'Ctl results sent to {reply_to}')
        finally:
            ch.basic_ack(delivery_tag=method.delivery_tag)

    def save_launches(self):
        if self.launches_fname is None:
            return
            
        with open(self.launches_fname, 'w') as f:
            json.dump(dict(map(lambda kv: (kv[0], dataclasses.asdict(kv[1])), self.launches.items())), f)
            Logging.get().info(f'Saved {len(self.launches)} launches to "{self.launches_fname}"')

    def delete_s3_object_with_retries(self, key, retries_count=5):
        delay = 0.5

        for _ in range(retries_count):
            try:
                self.s3.delete_object(Bucket=self.s3_bucket_name, Key=key)
                return
            except (botocore.exceptions.BotoCoreError, botocore.exceptions.ClientError) as e:
                if e.response.get('Error', {}).get('Code', {}) == 'OperationAborted':
                    Logging.get().warn(f'Failed to delete_object "{key}": OperationAborted. Retrying in {delay} seconds')
                    time.sleep(delay)
                    delay *= 2  
                else:
                    raise e  

        raise Exception(f'Failed to delete_object "{key}": {retries_count} retries exhausted')
                    

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--rmq_connection_url', type=str, default='amqp://guest:guest@rabbitmq:5672/%2F')
    parser.add_argument('--s3_endpoint_url', type=str, default='https://s3.ru-7.storage.selcloud.ru:443')
    parser.add_argument('--s3_bucket_name', type=str, default='neurolab')
    parser.add_argument('--s3_key_prefix', type=str, default='runners')
    parser.add_argument('--log_level', type=str, default='info')
    parser.add_argument('--launches_fname', type=str, default=None)
    parser.add_argument('--eol_duration', type=int, default=70)
    args = parser.parse_args()
    
    LOG = Logging.get()
    LOG.enable('syslog', False)
    LOG.enable('stdout', False)
    LOG.enable('verbose_stdout', True)
    LOG.set_log_level('all', logging.getLevelName(args.log_level.upper()))

    dispatcher = LaunchDispatcher(
        rmq_connection_url=args.rmq_connection_url,
        s3_endpoint_url=args.s3_endpoint_url,
        s3_bucket_name=args.s3_bucket_name,
        s3_key_prefix=args.s3_key_prefix,
        launches_fname=args.launches_fname,
        eol_duration=args.eol_duration,
    )

    dispatcher.run()

