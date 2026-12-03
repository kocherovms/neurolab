#!/usr/bin/env python3
"""make_launch.py — create a launch notebook from a target (model) notebook.

Historically the launch-notebook machinery lived *inside* the target model
notebook, in the `# LaunchIt!` section:

    ## LAUNCH_NOTEBOOK        (non-docker)
    ## DOCKER_LAUNCH_NOTEBOOK (docker)

Each of those cells did the same three things:

    1. allocate a fresh component version   -> RabbitMQ  (autoincrement)
    2. register the component               -> Nexus     (artifact registry)
    3. call `launchit.launchit(...)`        -> emit `<target>-launch<version>.ipynb`

...and relied on the launchit "collect / disable" rules to decide which indexed
`# @launchit.collect_<idx>` / `# @launchit.disable_<idx>` stanzas survive into
the launch notebook.

This script extracts that machinery into a standalone tool, so the model
notebook no longer has to carry it. The model notebook keeps only the
`@launchit.*` annotations (they remain the source of truth for what a launch
contains); the *creation* of the launch notebook now happens here.

Run it with the same Python interpreter as the notebooks (3.12+).

Usage
-----
    python 19_rl/make_launch.py TARGET.ipynb [--docker|--no-docker]
                                  [--collect IND ...] [--disable IND ...]
                                  [--optuna-study FILE.optuna]
                                  [--optuna-decisive-metric METRIC]
                                  [--version N] [--no-register]
                                  [--name MODEL_NAME] [--dir DIR] [--dry-run]

Defaults (identical to the embedded sections):

    non-docker       collect=['initrd', 'temp_config'],                       disable=[]
    docker           collect=['initrd', 'build_docker_launch',
                              'manual_run_docker_launch', 'temp_config'],     disable=[]
    docker + optuna  collect=['temp_config', 'optuna', 'initrd',
                              'build_docker_launch',
                              'optuna_run_docker_launch'],                    disable=[]

Examples
--------
    # plain (non-docker) train launch, default collect/disable indices
    python 19_rl/make_launch.py 19n_ppo_tr_frostbite_01.ipynb

    # docker launch (build + dispatch a docker image)
    python 19_rl/make_launch.py 19n_ppo_tr_frostbite_01.ipynb --docker

    # explicit indices + dry run (no network, no files written)
    python 19_rl/make_launch.py 19n_ppo_tr_frostbite_01.ipynb --docker \\
        --collect initrd build_docker_launch manual_run_docker_launch temp_config \\
        --disable --dry-run

Note: the launch notebook is written next to the target by default; use --dir to
change that, but keep the directory's basename equal to the subproject name
(e.g. .../19_rl) or the baked docker/artifact paths break.
"""

import argparse
import json
import os
import re
import subprocess
import sys

LAUNCHIT_ANNOTATION_RE = re.compile(r'^(?P<before>.*)#\s*@launchit\.(?P<cmd>[A-Za-z_]\w*)\s*$')
INDEXED_CMD_RE = re.compile(r'^(?P<base>collect|disable)_(?P<idx>\w+)$')
PLACEHOLDER_RE = re.compile(r'\$\{([A-Z_][A-Z0-9_]*)\}')

DEFAULT_COLLECT_NODOCKER = ['initrd', 'temp_config']
DEFAULT_COLLECT_DOCKER = ['initrd', 'build_docker_launch', 'manual_run_docker_launch', 'temp_config']
DEFAULT_COLLECT_DOCKER_OPTUNA = ['temp_config', 'optuna', 'initrd',
                                 'build_docker_launch', 'optuna_run_docker_launch']
DEFAULT_DISABLE = []


# --------------------------------------------------------------------------- #
# notebook / repo introspection
# --------------------------------------------------------------------------- #
def find_project_root(start_dir):
    """Locate the neurolab repo root: prefer git, fall back to a lib/launchit.py walk."""
    try:
        r = subprocess.run(['git', '-C', start_dir, 'rev-parse', '--show-toplevel'],
                           capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except FileNotFoundError:
        pass

    d = os.path.abspath(start_dir)
    while True:
        if os.path.isfile(os.path.join(d, 'lib', 'launchit.py')):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            return None
        d = parent


def resolve_notebook(arg):
    """Resolve the target notebook path; tolerate a missing '.ipynb' extension."""
    candidate = os.path.abspath(arg)
    if os.path.isfile(candidate):
        return candidate
    if not os.path.splitext(candidate)[1] and os.path.isfile(candidate + '.ipynb'):
        return candidate + '.ipynb'
    return None


def scan_indices(nb):
    """Return (collect_indices, disable_indices) advertised by the notebook, and placeholders."""
    collect, disable, placeholders = set(), set(), set()
    for cell in nb.get('cells', []):
        for line in cell.get('source', []):
            m = LAUNCHIT_ANNOTATION_RE.match(line.strip())
            if m:
                idx_m = INDEXED_CMD_RE.match(m.group('cmd'))
                if idx_m:
                    (collect if idx_m.group('base') == 'collect' else disable).add(idx_m.group('idx'))
            placeholders.update(PLACEHOLDER_RE.findall(line))
    return collect, disable, placeholders


# --------------------------------------------------------------------------- #
# side-effecting helpers (lazy imports so --help / --dry-run stay offline)
# --------------------------------------------------------------------------- #
def ensure_lib_on_path(project_root):
    """Put <repo>/lib on sys.path so the repo modules (launchit, autoincrement, ...) import."""
    lib = os.path.join(project_root, 'lib')
    if lib not in sys.path:
        sys.path.insert(0, lib)
    return lib


def load_launchit(project_root):
    ensure_lib_on_path(project_root)
    import launchit  # requires py3.12 (source uses PEP 701 f-strings)
    return launchit


def _quiet_syslog():
    """Disable the syslog sink when /dev/log is absent (launchit's Logging is noisy)."""
    if os.path.exists('/dev/log'):
        return
    try:
        from logging_utils import Logging
        Logging.get().enable('syslog', False)
    except Exception:
        pass


def allocate_version(uri):
    from autoincrement import Autoincrement
    return int(Autoincrement.get(uri))


def register_component(name, version, model_group_uri):
    from artifact_registry import ArtifactRegistry
    ArtifactRegistry(maven_group_id=model_group_uri).register_component(name, version)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def parse_args(argv):
    p = argparse.ArgumentParser(
        prog='make_launch.py',
        description='Create a launch notebook from a target model notebook '
                    '(extracted from the in-notebook LAUNCH_NOTEBOOK / DOCKER_LAUNCH_NOTEBOOK sections).',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument('target_notebook',
                   help='target model notebook, e.g. 19n_ppo_tr_frostbite_01.ipynb '
                        '(relative paths are resolved against the current directory)')

    dmode = p.add_mutually_exclusive_group()
    dmode.add_argument('--docker', dest='docker', action='store_true', default=False,
                       help='docker launch: PROJECT_ROOT_PATH=/neurolab and docker collect defaults (default)')
    dmode.add_argument('--no-docker', dest='docker', action='store_false',
                       help='plain launch: PROJECT_ROOT_PATH=<repo root> and non-docker collect defaults')

    p.add_argument('--collect', nargs='*', default=None, metavar='IND',
                   help='explicit collect_inds (space separated). Omit to use the mode default. '
                        'Pass with no values to collect nothing but wildcards.')
    p.add_argument('--disable', nargs='*', default=None, metavar='IND',
                   help='explicit disable_inds (space separated). Omit to use the default (empty).')
    p.add_argument('--collect-all', action='store_true',
                   help='collect every indexed collect stanza (collect_inds=None); overrides --collect')

    p.add_argument('--optuna-study', default=None, metavar='FILE.optuna',
                   help='Optuna study journal; sets OPTUNA_STUDY_FNAME/OPTUNA_STUDY_NAME for the launch')
    p.add_argument('--optuna-decisive-metric', default=None, metavar='METRIC',
                   help='sets OPTUNA_DECISIVE_METRIC for the launch')

    p.add_argument('--version', type=int, default=None, metavar='N',
                   help='use this component version instead of allocating a new one')
    p.add_argument('--no-register', action='store_true',
                   help='do not register the component in the artifact registry (Nexus)')
    p.add_argument('--name', default=None, metavar='MODEL_NAME',
                   help='override MODEL_NAME (default: target notebook stem)')
    p.add_argument('--dir', default=None, metavar='DIR',
                   help='output directory (default: the target notebook directory)')
    p.add_argument('--dry-run', action='store_true',
                   help='print the plan (indices, expandvars, output path) without touching network or disk')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    log = lambda s='': print(s, flush=True)

    notebook_fname = resolve_notebook(args.target_notebook)
    if notebook_fname is None:
        log(f'ERROR: target notebook not found: {args.target_notebook}')
        return 2
    notebook_dir = os.path.dirname(notebook_fname)
    notebook_basename = os.path.basename(notebook_fname)
    self_name = os.path.splitext(notebook_basename)[0]

    project_root = find_project_root(notebook_dir)
    if project_root is None:
        log(f'ERROR: could not locate the neurolab repo root above {notebook_dir}')
        return 2

    subproject_name = os.path.basename(notebook_dir)
    model_group_uri = f'com.develorium.{os.path.basename(project_root)}.{subproject_name}'
    model_name = args.name or self_name
    lc_uri = f'{model_group_uri}.{model_name}'

    # repo modules (launchit, autoincrement, artifact_registry, ...) live in <repo>/lib
    ensure_lib_on_path(project_root)

    with open(notebook_fname) as f:
        nb = json.load(f)
    avail_collect, avail_disable, placeholders = scan_indices(nb)

    # ----- collect / disable resolution (mode defaults) -----
    if args.collect_all:
        collect_inds = None  # collect everything
    elif args.collect is not None:
        collect_inds = list(args.collect)
    elif args.optuna_study and args.docker:
        collect_inds = list(DEFAULT_COLLECT_DOCKER_OPTUNA)
    elif args.docker:
        collect_inds = list(DEFAULT_COLLECT_DOCKER)
    else:
        collect_inds = list(DEFAULT_COLLECT_NODOCKER)

    disable_inds = list(DEFAULT_DISABLE) if args.disable is None else list(args.disable)

    # ----- index validation against the notebook -----
    warnings = []
    if collect_inds is not None:
        for ind in collect_inds:
            if ind not in avail_collect:
                warnings.append(f'collect index "{ind}" not found in the notebook '
                                f'(available: {sorted(avail_collect) or "none"})')
    for ind in disable_inds:
        if ind not in avail_disable:
            warnings.append(f'disable index "{ind}" not found in the notebook '
                            f'(available: {sorted(avail_disable) or "none"})')

    # ----- output path -----
    # Default: next to the target notebook. This matters: launchit derives the
    # launch notebook's subproject (and therefore the artifact group, initrd path,
    # docker relative paths) from the basename of the output directory. Keeping the
    # notebook's own directory preserves the correct subproject automatically.
    out_dir = os.path.abspath(args.dir) if args.dir else notebook_dir

    # ----- expandvars (MODEL_VERSION filled once the version is known) -----
    expandvars = dict(
        PROJECT_ROOT_PATH='/neurolab' if args.docker else project_root,
        BUILD_PROJECT_ROOT_PATH=project_root,
        MODEL_GROUP_URI=model_group_uri,
        MODEL_NAME=model_name,
        LAUNCH_GOAL='train',
    )
    if args.optuna_study:
        study_fname = os.path.abspath(args.optuna_study)
        expandvars['OPTUNA_STUDY_FNAME'] = study_fname
        expandvars['OPTUNA_STUDY_NAME'] = os.path.splitext(os.path.basename(study_fname))[0]
    if args.optuna_decisive_metric:
        expandvars['OPTUNA_DECISIVE_METRIC'] = args.optuna_decisive_metric

    # ----- report plan -----
    mode = 'DOCKER_LAUNCH_NOTEBOOK' if args.docker else 'LAUNCH_NOTEBOOK'
    log(f'target      : {notebook_fname}')
    log(f'mode        : {mode}')
    log(f'repo root   : {project_root}')
    log(f'component   : {model_name}  ({lc_uri})')
    log(f'collect_inds: {"<all>" if collect_inds is None else collect_inds}')
    log(f'disable_inds: {disable_inds}')
    log(f'available   : collect={sorted(avail_collect) or "none"}  disable={sorted(avail_disable) or "none"}')
    log(f'output dir  : {out_dir}')
    for w in warnings:
        log(f'WARNING: {w}')

    # placeholder coverage check (OPTUNA_* / LAUNCHIT_FNAME are optional by design;
    # MODEL_VERSION is filled right after version allocation)
    OPTIONAL = {'LAUNCHIT_FNAME', 'MODEL_VERSION', 'OPTUNA_STUDY_FNAME',
                'OPTUNA_STUDY_NAME', 'OPTUNA_DECISIVE_METRIC'}
    missing = sorted(ph for ph in placeholders
                     if ph not in expandvars and ph not in OPTIONAL)
    if missing:
        log(f'WARNING: placeholders not covered by expandvars (left literal): {missing}')
    if out_dir != notebook_dir and os.path.basename(out_dir) != subproject_name:
        log(f'WARNING: output dir basename "{os.path.basename(out_dir)}" != subproject "{subproject_name}"; '
            f'the generated notebook will infer the wrong subproject (docker paths/artifact group). '
            f'Prefer --dir <path ending in {subproject_name}>.')

    # ----- dry run stops here -----
    if args.dry_run:
        ev = dict(expandvars)
        ev['MODEL_VERSION'] = args.version if args.version is not None else '<allocated>'
        log('')
        log('dry-run: expandvars would be:')
        for k in sorted(ev):
            log(f'    {k} = {ev[k]!r}')
        log('dry-run: would call '
            f'launchit.launchit(<target>, launch_serial=<version>, dir_name={out_dir!r}, '
            f'collect_inds={collect_inds!r}, disable_inds={disable_inds!r})')
        return 0

    # ----- allocate / take version -----
    if args.version is not None:
        component_version = args.version
        log(f'version     : {component_version} (explicit)')
    else:
        component_version = allocate_version(lc_uri)
        log(f'version     : {component_version} (allocated via autoincrement)')
    assert component_version > 0, f'component version must be > 0, got {component_version}'

    expandvars['MODEL_VERSION'] = component_version

    # ----- register component -----
    if args.no_register:
        log('registration: skipped (--no-register)')
    else:
        register_component(model_name, component_version, model_group_uri)
        log('registration: done')

    # ----- generate the launch notebook -----
    launchit = load_launchit(project_root)
    _quiet_syslog()
    os.makedirs(out_dir, exist_ok=True)

    launch_fname = launchit.launchit(
        notebook_fname,
        launch_serial=component_version,
        expandvars=expandvars,
        dir_name=out_dir,
        collect_inds=collect_inds,
        disable_inds=disable_inds,
    )
    log(f'created     : {launch_fname}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
