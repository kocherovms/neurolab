#!/usr/bin/env python3
"""launch_dispatcher_ctl.py - control plane CLI for launch_dispatcher.

Talks to the running launch_dispatcher over RabbitMQ (queue
`launch_dispatcher_ctl`) and asks it to inspect or mutate its internal state.

Commands
--------
  runner ls              list active runners (dispatcher's view):
                         runner_id, host, name, appeared_at, eol_time, eol_in,
                         launch_id, duration, container_name, abort_launch_id,
                         is_paused
  runner pause [all|RUNNER_ID]
                         pause a runner (or all runners): it is no longer
                         assigned pending launches, its current launch is
                         allowed to finish. Any queued duplicate launches for
                         that runner are dropped and put back to PENDING.
                         Without an argument pauses all runners.
  runner unpause [all|RUNNER_ID]
                         make paused runner(s) available for new launches again.
                         Without an argument unpauses all runners.
  runner abort RUNNER_ID abort the launch the runner is currently executing:
                         dispatcher drops the launch, tells the waiter it
                         failed, and asks the runner to remove the container.
  launch ls              list launches known to the dispatcher:
                         id, created_at, status, runner_id(s), duration,
                         container_name, aborting
                         (-v / --verbose adds reply_to and request)
  launch abort ID        drop a launch (exact id or unique prefix). If it is
                         running on a runner, the runner is told to abort it.
  launch clear           drop all PENDING launches (nothing changes for launches
                         that are already running on runners).

Runner selectors accept an exact runner_id or a unique prefix of runner_id.
Launch selectors accept an exact launch id or a unique prefix.

Usage
-----
    python bin/launch_dispatcher_ctl.py runner ls
    python bin/launch_dispatcher_ctl.py runner pause all
    python bin/launch_dispatcher_ctl.py runner pause baki_1.1
    python bin/launch_dispatcher_ctl.py runner unpause all
    python bin/launch_dispatcher_ctl.py runner abort baki_1792615327.040
    python bin/launch_dispatcher_ctl.py launch ls
    python bin/launch_dispatcher_ctl.py launch ls -v
    python bin/launch_dispatcher_ctl.py launch abort 19n_ppo_tr_frostbite_02:15_179...
    python bin/launch_dispatcher_ctl.py launch clear

    # options may go before or after the subcommand
    python bin/launch_dispatcher_ctl.py --json launch ls
    python bin/launch_dispatcher_ctl.py launch ls --json
    python bin/launch_dispatcher_ctl.py --rmq_connection_url URL runner ls

The CLI needs `pika` (the 3.12 venv in the workspace has it, e.g.
`/home/node/.openclaw/workspace-rick/rl312/bin/python`).

Note: the dispatcher must be running code that declares the
`launch_dispatcher_ctl` queue (lib/launch_dispatcher.py, `on_ctl_request`).
Against an older dispatcher the command times out with a hint to check that.
"""

import argparse
import json
import os
import sys
import time

import pika

RMQ_DEFAULT_CONNECTION_URL = os.environ.get('RMQ_CONNECTION_URL', 'amqp://guest:guest@rabbitmq:5672/%2F')
RMQ_CTL_QUEUE_NAME = os.environ.get('LAUNCH_DISPATCHER_CTL_QUEUE', 'launch_dispatcher_ctl')
RMQ_MAGIC_REPLY_QUEUE_NAME = 'amq.rabbitmq.reply-to'


class CtlError(Exception):
    pass


def request_dispatcher(request, rmq_connection_url, timeout=10.0, queue_name=None):
    """Send one JSON request to the dispatcher and return the decoded reply."""
    queue_name = queue_name or RMQ_CTL_QUEUE_NAME
    connection = pika.BlockingConnection(pika.URLParameters(rmq_connection_url))
    try:
        channel = connection.channel()
        try:
            channel.queue_declare(queue=queue_name, passive=True)
        except pika.exceptions.AMQPChannelError as e:
            raise CtlError(
                f'control queue "{queue_name}" is not declared: the dispatcher is not '
                f'running or is running code without the ctl queue ({e})'
            )
        state = {'body': None}

        def on_reply(ch, method, properties, body):
            state['body'] = body

        channel.basic_consume(
            queue=RMQ_MAGIC_REPLY_QUEUE_NAME,
            on_message_callback=on_reply,
            auto_ack=True,
        )
        properties = pika.spec.BasicProperties(
            reply_to=RMQ_MAGIC_REPLY_QUEUE_NAME,
            delivery_mode=pika.DeliveryMode.Persistent,
        )
        channel.basic_publish(
            exchange='',
            routing_key=queue_name,
            body=json.dumps(request).encode(),
            properties=properties,
        )

        deadline = time.monotonic() + timeout
        while state['body'] is None and time.monotonic() < deadline:
            connection.process_data_events(time_limit=0.05)

        if state['body'] is None:
            raise CtlError(
                f'no response from launch_dispatcher within {timeout:g}s '
                f'(queue "{queue_name}"): is the dispatcher running and restarted '
                f'with the launch_dispatcher_ctl queue declared?'
            )

        try:
            response = json.loads(state['body'].decode())
        except Exception as e:
            raise CtlError(f'bad dispatcher response: {e}: {state["body"]!r}')
        if not response.get('ok'):
            raise CtlError(response.get('error', 'unknown dispatcher error'))
        return response
    finally:
        try:
            connection.close()
        except Exception:
            pass


def format_time(ts):
    if ts is None:
        return '-'
    try:
        return time.strftime('%Y-%m-%d %H:%M:%S %Z', time.localtime(float(ts)))
    except (TypeError, ValueError, OSError):
        return str(ts)


def format_optional(v):
    return '-' if v is None else str(v)


def format_duration(seconds):
    if seconds is None:
        return '-'
    try:
        total = int(round(float(seconds)))
    except (TypeError, ValueError):
        return str(seconds)
    sign = '-' if total < 0 else ''
    total = abs(total)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f'{sign}{hours:02d}:{minutes:02d}:{secs:02d}'


def compact_json(v):
    return json.dumps(v, ensure_ascii=False, separators=(',', ':')) if v is not None else '-'


def print_table(headers, rows):
    widths = [len(h) for h in headers]
    for row in rows:
        for i in range(len(headers)):
            widths[i] = max(widths[i], len(str(row[i])))
    line = '  '.join(h.ljust(w) for h, w in zip(headers, widths))
    print(line)
    print('-' * len(line))
    for row in rows:
        print('  '.join(str(c).ljust(w) for c, w in zip(row, widths)))
    print(f'({len(rows)} row(s))')


def format_runners(response):
    now = response.get('now')
    headers = [
        'runner_id', 'host', 'name', 'appeared_at', 'eol_time', 'eol_in',
        'launch_id', 'duration', 'container_name', 'abort_launch_id',
        'is_paused',
    ]
    rows = []
    for r in response.get('runners', []):
        eol_time = r.get('eol_time')
        eol_in = '-'
        if eol_time is not None and now is not None:
            eol_in = f'{eol_time - now:.1f}'
        rows.append([
            r.get('id') or r.get('name') or '-',
            r.get('host') or '-',
            r.get('name') or '-',
            format_time(r.get('appeared_at')),
            format_time(eol_time),
            eol_in,
            format_optional(r.get('launch_id')),
            format_duration(r.get('launch_duration')),
            format_optional(r.get('launch_container_name')),
            format_optional(r.get('abort_launch_id')),
            'yes' if r.get('is_paused') else 'no',
        ])
    return headers, rows


def format_launches(response, verbose=False):
    headers = ['id', 'created_at', 'status', 'runner_id', 'duration', 'container_name', 'aborting']
    if verbose:
        headers += ['reply_to', 'request']
    rows = []
    for l in response.get('launches', []):
        runners = l.get('runners') or []
        row = [
            l.get('id') or '-',
            format_time(l.get('created_at')),
            l.get('status') or '-',
            ','.join(runners) if runners else '-',
            format_duration(l.get('launch_duration')),
            format_optional(l.get('launch_container_name')),
            'yes' if l.get('aborting') else 'no',
        ]
        if verbose:
            row += [
                format_optional(l.get('reply_to')),
                compact_json(l.get('request')),
            ]
        rows.append(row)
    return headers, rows


def cmd_runner_ls(client, args):
    response = client(dict(cmd='runner_ls'))
    if args.json:
        print(json.dumps(response, ensure_ascii=False, indent=2))
        return
    headers, rows = format_runners(response)
    print_table(headers, rows)


def cmd_runner_pause(client, args):
    response = client(dict(cmd='runner_pause', runner_id=args.runner_id))
    if args.json:
        print(json.dumps(response, ensure_ascii=False, indent=2))
        return
    ids = response.get('runner_ids') or []
    print(f'paused  : {len(ids)}')
    for runner_id in ids:
        print(f'  {runner_id}')
    requeued = response.get('requeued_launches') or []
    if requeued:
        print(f'requeued: {len(requeued)}')
        for launch_id in requeued:
            print(f'  {launch_id}')


def cmd_runner_unpause(client, args):
    response = client(dict(cmd='runner_unpause', runner_id=args.runner_id))
    if args.json:
        print(json.dumps(response, ensure_ascii=False, indent=2))
        return
    ids = response.get('runner_ids') or []
    print(f'unpaused: {len(ids)}')
    for runner_id in ids:
        print(f'  {runner_id}')


def cmd_runner_abort(client, args):
    response = client(dict(cmd='runner_abort', runner_id=args.runner_id))
    if args.json:
        print(json.dumps(response, ensure_ascii=False, indent=2))
        return
    print(f'runner  : {format_optional(response.get("runner_id", response.get("runner")))}')
    print(f'host    : {format_optional(response.get("host"))}')
    print(f'name    : {format_optional(response.get("name"))}')
    print(f'launch  : {response.get("launch_id")}')
    print(f'aborted : {", ".join(response.get("runner_ids") or []) or "no runner"}')
    print(f'dropped : {"yes" if response.get("launch_dropped") else "no launch record"}')


def cmd_launch_ls(client, args):
    response = client(dict(cmd='launch_ls'))
    if args.json:
        print(json.dumps(response, ensure_ascii=False, indent=2))
        return
    headers, rows = format_launches(response, verbose=args.verbose)
    print_table(headers, rows)


def cmd_launch_abort(client, args):
    response = client(dict(cmd='launch_abort', launch_id=args.launch_id))
    if args.json:
        print(json.dumps(response, ensure_ascii=False, indent=2))
        return
    print(f'launch  : {response.get("launch_id")}')
    print(f'aborted : {", ".join(response.get("runner_ids") or []) or "no runner"}')
    print(f'dropped : {"yes" if response.get("launch_dropped") else "no launch record"}')


def cmd_launch_clear(client, args):
    response = client(dict(cmd='launch_clear'))
    if args.json:
        print(json.dumps(response, ensure_ascii=False, indent=2))
        return
    cleared = response.get('cleared') or []
    print(f'cleared : {len(cleared)}')
    for launch_id in cleared:
        print(f'  {launch_id}')


def parse_args(argv):
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--rmq_connection_url', default=argparse.SUPPRESS,
                        help='RabbitMQ connection URL')
    common.add_argument('--timeout', type=float, default=argparse.SUPPRESS,
                        help='seconds to wait for the dispatcher reply (default 10)')
    common.add_argument('--json', action='store_true', default=argparse.SUPPRESS,
                        help='JSON output')
    common.add_argument('-v', '--verbose', action='store_true', default=argparse.SUPPRESS,
                        help='verbose output (launch ls: add reply_to and request)')

    p = argparse.ArgumentParser(
        prog='launch_dispatcher_ctl.py',
        description='Inspect and control a running launch_dispatcher via RabbitMQ.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument('--rmq_connection_url', default=RMQ_DEFAULT_CONNECTION_URL,
                   help='RabbitMQ connection URL (default: repo default URL)')
    p.add_argument('--timeout', type=float, default=10.0,
                   help='seconds to wait for the dispatcher reply (default 10)')
    p.add_argument('--json', action='store_true', help='JSON output')
    p.add_argument('-v', '--verbose', action='store_true',
                   help='verbose output (launch ls: add reply_to and request)')

    sub = p.add_subparsers(dest='group', required=True)

    p_runner = sub.add_parser('runner', help='runner commands')
    runner_sub = p_runner.add_subparsers(dest='action', required=True)
    p_rls = runner_sub.add_parser('ls', parents=[common], help='list active runners')
    p_rls.set_defaults(func=cmd_runner_ls)
    p_rpause = runner_sub.add_parser('pause', parents=[common],
                                     help='pause runner(s): do not assign new launches (default: all)')
    p_rpause.add_argument('runner_id', nargs='?', default='all',
                          help='"all" or runner id (exact or unique prefix); default: all')
    p_rpause.set_defaults(func=cmd_runner_pause)
    p_runpause = runner_sub.add_parser('unpause', parents=[common],
                                       help='unpause runner(s) (default: all)')
    p_runpause.add_argument('runner_id', nargs='?', default='all',
                            help='"all" or runner id (exact or unique prefix); default: all')
    p_runpause.set_defaults(func=cmd_runner_unpause)
    p_rabort = runner_sub.add_parser('abort', parents=[common],
                                     help='abort the launch the runner is executing')
    p_rabort.add_argument('runner_id', help='runner id (exact or unique prefix)')
    p_rabort.set_defaults(func=cmd_runner_abort)

    p_launch = sub.add_parser('launch', help='launch commands')
    launch_sub = p_launch.add_subparsers(dest='action', required=True)
    p_lls = launch_sub.add_parser('ls', parents=[common], help='list launches')
    p_lls.set_defaults(func=cmd_launch_ls)
    p_labort = launch_sub.add_parser('abort', parents=[common],
                                     help='drop a launch (and abort it on its runner)')
    p_labort.add_argument('launch_id', help='launch id (exact or unique prefix)')
    p_labort.set_defaults(func=cmd_launch_abort)
    p_lclear = launch_sub.add_parser('clear', parents=[common],
                                     help='drop all PENDING launches')
    p_lclear.set_defaults(func=cmd_launch_clear)

    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        def client(request):
            return request_dispatcher(
                request,
                rmq_connection_url=args.rmq_connection_url,
                timeout=args.timeout,
            )
        args.func(client, args)
        return 0
    except CtlError as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
