#!/usr/bin/env python3
"""optuna_journal_ctl.py - manual surgery on an optuna append-only journal (.optuna).

Optuna's JournalStorage is append-only and has no operation for deleting a
trial or editing a finished trial's result.  This tool edits the journal file
directly (atomically, with a backup and a lock that matches optuna's own
`JournalFileSymlinkLock`), then verifies the result by replaying it through
optuna when optuna is importable.

Commands
--------
  drop        requeue a launch (trial) so the next study restart picks exactly
              that slot again.  The trial keeps its trial_id, params (op5) and
              GridSampler attrs (op9: search_space/grid_id), its result (op6)
              is reset to WAITING with values=None, and its MODEL_VERSION
              user attr is removed.  On the next `study.ask()` optuna pops the
              WAITING trial, reuses the stored params/grid and tells the new
              result into the same trial number - no renumbering, no duplicate
              grid, no re-running of completed trials.

              With --purge, physically remove the trial's records and renumber
              later trials (legacy behaviour; GridSampler will then assign
              grid_id=trial.number, so a middle-grid retry is not exact).

  set-result  patch a trial's result (state=COMPLETE, values=[VALUE]).
              Existing op6 result record is edited in place (optuna's replay
              ignores updates to finished trials from another worker, so an
              appended record would be silently dropped).  If the trial has
              no op6 yet (still RUNNING / never told), an op6 record is
              appended.  datetime_complete is kept if already present.

  ls          list the trials in the journal: trial_id, MODEL_VERSION,
              state, result value, result date (datetime_complete) and params.
              Params are printed as kwargs by default (a=1, b=True); use
              --dict for Python-dict form, --json for raw JSON.

Trial selector (mutually exclusive):
  --trial_id N          journal trial_id (0-based, == order of op4 records)
  --model_version V     value of the trial's MODEL_VERSION user attr (op8);
                        if several trials carry that version the tool refuses
                        and asks for --trial_id.

Usage
-----
    python bin/optuna_journal_ctl.py JOURNAL ls              # params as kwargs: a=1, b=True
    python bin/optuna_journal_ctl.py JOURNAL ls --dict     # params as a dict: {'a': 1, 'b': True}
    python bin/optuna_journal_ctl.py JOURNAL ls --json
    python bin/optuna_journal_ctl.py JOURNAL drop --model_version=XXX
    python bin/optuna_journal_ctl.py JOURNAL drop --trial_id=XXX
    python bin/optuna_journal_ctl.py JOURNAL set-result --model_version=XXX --value=YYY
    python bin/optuna_journal_ctl.py JOURNAL set-result --trial_id=XXX --value=YYY

JOURNAL may be a file path or a bare study name (e.g. `19d_study_1.1`), which
is looked up under `<repo>/19_rl/optuna/**/` (then 18_rl, 17_rl).

Options: --dry-run (show the plan + verify, write nothing), --no-backup.
"""

import argparse
import contextlib
import glob
import json
import math
import os
import shutil
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone

# optuna JournalOperation codes
OP_CREATE_STUDY = 0
OP_DELETE_STUDY = 1
OP_SET_STUDY_USER_ATTR = 2
OP_SET_STUDY_SYSTEM_ATTR = 3
OP_CREATE_TRIAL = 4
OP_SET_TRIAL_PARAM = 5
OP_SET_TRIAL_STATE_VALUES = 6
OP_SET_TRIAL_INTERMEDIATE_VALUE = 7
OP_SET_TRIAL_USER_ATTR = 8
OP_SET_TRIAL_SYSTEM_ATTR = 9
OP_DISCARD_TRIALS = 10

TRIAL_OP_CODES = (OP_SET_TRIAL_PARAM, OP_SET_TRIAL_STATE_VALUES,
                  OP_SET_TRIAL_INTERMEDIATE_VALUE, OP_SET_TRIAL_USER_ATTR,
                  OP_SET_TRIAL_SYSTEM_ATTR)

TRIAL_STATE_NAMES = {
    0: 'RUNNING',
    1: 'COMPLETE',
    2: 'PRUNED',
    3: 'FAIL',
    4: 'WAITING',
}


class JournalError(Exception):
    pass


def dumps_record(rec):
    # optuna writes compact JSON with default json.dumps settings; verified
    # byte-identical round-trip over all journals in the repo.
    return json.dumps(rec, separators=(',', ':'))


# --------------------------------------------------------------------------- #
# journal resolution / lock / IO
# --------------------------------------------------------------------------- #
def find_repo_root(start):
    cur = os.path.abspath(start)
    while True:
        if os.path.isdir(os.path.join(cur, '.git')):
            return cur
        parent = os.path.dirname(cur)
        if parent == cur:
            return None
        cur = parent


def resolve_journal(arg):
    """Accept a path or a bare study name; return an absolute existing path."""
    p = os.path.abspath(arg)
    if os.path.isfile(p):
        return p
    if not arg.endswith('.optuna') and os.path.isfile(p + '.optuna'):
        return p + '.optuna'

    fname = arg if arg.endswith('.optuna') else arg + '.optuna'
    roots = [find_repo_root(os.getcwd()), os.environ.get('NEUROLAB_ROOT'),
             '/home/misha/dev/mine/neurolab']
    seen_roots = set()
    for root in roots:
        if not root:
            continue
        root = os.path.abspath(root)
        if root in seen_roots:
            continue
        seen_roots.add(root)
        hits = []
        for sub in ('19_rl', '18_rl', '17_rl'):
            base = os.path.join(root, sub, 'optuna')
            if not os.path.isdir(base):
                continue
            hits.extend(glob.glob(os.path.join(base, '**', fname), recursive=True))
        hits = sorted(set(os.path.abspath(h) for h in hits))
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise JournalError(
                f'journal name "{arg}" is ambiguous; candidates:\n  ' + '\n  '.join(hits)
            )
    raise JournalError(f'journal not found: {arg}')


class JournalLock:
    """Same symlink-lock protocol optuna's JournalFileSymlinkLock uses."""

    def __init__(self, path, grace_period=30.0):
        self.path = path
        self.lock_file = path + '.lock'
        self.grace_period = grace_period
        self._held = False

    def acquire(self):
        target = os.path.abspath(self.path)
        sleep_secs = 0.001
        mtime = None
        last_update = time.monotonic()
        while True:
            try:
                os.symlink(target, self.lock_file)
                self._held = True
                return
            except FileExistsError:
                try:
                    st = os.stat(self.lock_file)
                except FileNotFoundError:
                    continue
                if mtime != st.st_mtime:
                    mtime = st.st_mtime
                    last_update = time.monotonic()
                if self.grace_period is not None and \
                        time.monotonic() - last_update > self.grace_period:
                    print(f'warning: breaking stale journal lock {self.lock_file}',
                          file=sys.stderr)
                    self._remove_lock()
                    mtime = None
                    sleep_secs = 0.001
                    continue
                time.sleep(sleep_secs)
                sleep_secs = min(sleep_secs * 2, 1.0)

    def _remove_lock(self):
        try:
            os.unlink(self.lock_file)
        except FileNotFoundError:
            pass

    def release(self):
        if self._held:
            self._remove_lock()
            self._held = False


@contextlib.contextmanager
def journal_lock(path, grace_period=30.0):
    lock = JournalLock(path, grace_period=grace_period)
    lock.acquire()
    try:
        yield
    finally:
        lock.release()


def read_journal(path):
    """Return (raw_lines, records).  Rejects malformed lines."""
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    raw = text.splitlines()
    lines, recs = [], []
    for i, line in enumerate(raw):
        if not line.strip():
            raise JournalError(f'{path}:{i + 1}: empty line in journal')
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as e:
            raise JournalError(f'{path}:{i + 1}: malformed JSON: {e}')
        if not isinstance(rec, dict) or 'op_code' not in rec:
            raise JournalError(f'{path}:{i + 1}: record has no op_code')
        lines.append(line)
        recs.append(rec)
    return lines, recs


def backup_path(path):
    stamp = time.strftime('%Y%m%d-%H%M%S')
    base = f'{path}.bak-{stamp}'
    if not os.path.exists(base):
        return base
    n = 1
    while os.path.exists(f'{base}-{n}'):
        n += 1
    return f'{base}-{n}'


def write_journal_atomic(path, new_lines):
    """Write lines to a temp file next to path, verify, then os.replace()."""
    directory = os.path.dirname(os.path.abspath(path)) or '.'
    mode = os.stat(path).st_mode & 0o7777
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + '.', suffix='.tmp',
                               dir=directory)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write('\n'.join(new_lines) + '\n')
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, mode)
        return tmp
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def replace_file(tmp, path):
    os.replace(tmp, path)
    with contextlib.suppress(OSError):
        dfd = os.open(os.path.dirname(os.path.abspath(path)) or '.', os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)


# --------------------------------------------------------------------------- #
# journal scan
# --------------------------------------------------------------------------- #
def scan_journal(recs):
    """Build per-trial info by replaying the journal structure (read-only).

    Returns (trials, study_names).  trial_id == index of the op4 record.
    """
    study_names = {}
    next_study_id = 0
    trials = []
    numbers_by_study = {}

    for i, rec in enumerate(recs):
        op = rec.get('op_code')
        if op == OP_CREATE_STUDY:
            name = rec.get('study_name')
            if name not in study_names.values():
                study_names[next_study_id] = name
                next_study_id += 1
        elif op == OP_DELETE_STUDY:
            study_names.pop(rec.get('study_id'), None)
        elif op == OP_CREATE_TRIAL:
            sid = rec.get('study_id')
            number = numbers_by_study.get(sid, 0)
            numbers_by_study[sid] = number + 1
            state = rec.get('state', 0)
            trials.append({
                'tid': len(trials),
                'number': number,
                'study_id': sid,
                'study_name': study_names.get(sid, f'study#{sid}'),
                'op4_line': i,
                'start': rec.get('datetime_start'),
                'state': state,
                'values': rec.get('values', None) if state != 0 else None,
                'complete': rec.get('datetime_complete'),
                'op6_lines': [],
                'user_attrs': dict(rec.get('user_attrs') or {}),
                'params': {},
                'grid_id': None,
                'search_space': None,
            })
        elif op in TRIAL_OP_CODES:
            tid = rec.get('trial_id')
            if tid is None or not (0 <= tid < len(trials)):
                raise JournalError(
                    f'record #{i} (op={op}) references unknown trial_id={tid} '
                    f'(trials created so far: {len(trials)})'
                )
            t = trials[tid]
            if op == OP_SET_TRIAL_PARAM:
                t['params'][rec.get('param_name')] = decode_param(rec)
            elif op == OP_SET_TRIAL_STATE_VALUES:
                t['state'] = rec.get('state', t['state'])
                if 'values' in rec:
                    t['values'] = rec.get('values')
                if rec.get('datetime_complete'):
                    t['complete'] = rec.get('datetime_complete')
                if rec.get('datetime_start'):
                    t['start'] = rec.get('datetime_start')
                t['op6_lines'].append(i)
            elif op == OP_SET_TRIAL_USER_ATTR:
                t['user_attrs'].update(rec.get('user_attr') or {})
            elif op == OP_SET_TRIAL_SYSTEM_ATTR:
                sa = rec.get('system_attr') or {}
                if 'grid_id' in sa:
                    t['grid_id'] = sa['grid_id']
                if 'search_space' in sa:
                    t['search_space'] = sa['search_space']
    return trials, study_names


def decode_param(rec):
    internal = rec.get('param_value_internal')
    try:
        dist = json.loads(rec.get('distribution') or '{}')
        name = dist.get('name')
        if name == 'CategoricalDistribution':
            choices = dist.get('attributes', {}).get('choices', [])
            if isinstance(internal, int) and 0 <= internal < len(choices):
                return choices[internal]
    except (ValueError, TypeError):
        pass
    return internal


def state_name(state):
    return TRIAL_STATE_NAMES.get(state, str(state))


def resolve_trial(trials, trial_id=None, model_version=None):
    if trial_id is not None:
        if not (0 <= trial_id < len(trials)):
            raise JournalError(
                f'trial_id={trial_id} out of range (journal has {len(trials)} trials: '
                f'0..{len(trials) - 1})'
            )
        return trials[trial_id]
    assert model_version is not None
    want = str(model_version)
    matches = [t for t in trials
               if str(t['user_attrs'].get('MODEL_VERSION')) == want]
    if not matches:
        versions = sorted({str(t['user_attrs']['MODEL_VERSION']) for t in trials
                           if 'MODEL_VERSION' in t['user_attrs']},
                          key=lambda s: (not s.isdigit(), s))
        tail = ', '.join(versions[:30]) + (' ...' if len(versions) > 30 else '')
        raise JournalError(
            f'no trial with MODEL_VERSION={want} in this journal '
            f'({len(versions)} known versions: {tail or "none"})'
        )
    if len(matches) > 1:
        ids = ', '.join(str(t['tid']) for t in matches)
        raise JournalError(
            f'MODEL_VERSION={want} matches several trials ({ids}); '
            f'disambiguate with --trial_id'
        )
    return matches[0]


def describe_trial(t):
    return (f'trial_id={t["tid"]} number={t["number"]} study={t["study_name"]!r} '
            f'model_version={t["user_attrs"].get("MODEL_VERSION")!r} '
            f'state={state_name(t["state"])} values={t["values"]!r} '
            f'grid_id={t["grid_id"]!r} params={t["params"]!r}')


def format_result(values):
    if values is None:
        return '-'
    if len(values) == 1:
        return str(values[0])
    return json.dumps(values, ensure_ascii=False)


def format_param_value(v):
    """kwargs-style value: no quotes for strings, True/False/None literals."""
    if isinstance(v, bool) or v is None:
        return repr(v)
    if isinstance(v, str):
        return v
    if isinstance(v, (int, float)):
        return str(v)
    return json.dumps(v, ensure_ascii=False, separators=(',', ':'))


def format_params(params):
    """Format trial params as grep-friendly kwargs: a=1, b=True, c=text."""
    return ', '.join(f'{k}={format_param_value(v)}' for k, v in params.items())


def format_params_dict(params):
    """Format trial params as a Python dict literal: {'a': 1, 'b': True}."""
    return repr(params)


def print_listing(trials, as_json=False, params_style='kwargs'):
    """Print the journal contents as a table (or JSON)."""
    rows = []
    for t in trials:
        rows.append({
            'trial_id': t['tid'],
            'model_version': t['user_attrs'].get('MODEL_VERSION'),
            'state': state_name(t['state']),
            'result': t['values'] if t['values'] is not None else None,
            'result_date': t['complete'],
            'params': t['params'],
        })
    if as_json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return

    headers = ['trial_id', 'model_version', 'state', 'result', 'result_date', 'params']
    table = []
    for r in rows:
        table.append([
            str(r['trial_id']),
            '' if r['model_version'] is None else str(r['model_version']),
            r['state'],
            format_result(r['result']),
            r['result_date'] or '-',
            format_params_dict(r['params']) if params_style == 'dict'
            else format_params(r['params']),
        ])
    widths = [len(h) for h in headers]
    for row in table:
        for i in range(len(headers) - 1):
            widths[i] = max(widths[i], len(row[i]))
    line = '  '.join(h.ljust(w) for h, w in zip(headers[:-1], widths[:-1])) + '  ' + headers[-1]
    print(line)
    print('-' * len(line))
    for row in table:
        print('  '.join(c.ljust(w) for c, w in zip(row[:-1], widths[:-1])) + '  ' + row[-1])
    print(f'({len(rows)} trial(s))')


# --------------------------------------------------------------------------- #
# drop
# --------------------------------------------------------------------------- #
def plan_drop(lines, recs, trials, tid):
    """Hard delete: remove all records of a trial and renumber later trials."""
    new_lines = []
    removed = 0
    renumbered = 0
    op4_seen = -1
    for line, rec in zip(lines, recs):
        op = rec.get('op_code')
        if op == OP_CREATE_TRIAL:
            op4_seen += 1
            if op4_seen == tid:
                removed += 1
                continue
            new_lines.append(line)
            continue
        t = rec.get('trial_id')
        if t is not None:
            if t == tid:
                removed += 1
                continue
            if t > tid:
                rec = dict(rec)
                rec['trial_id'] = t - 1
                new_lines.append(dumps_record(rec))
                renumbered += 1
                continue
        new_lines.append(line)
    return new_lines, removed, renumbered


def plan_requeue(lines, recs, trials, tid):
    """Turn a trial into a WAITING tombstone keeping params/grid_id/trial_id."""
    t = trials[tid]
    if t['state'] == 4:
        raise JournalError(
            f'trial_id={tid} is already WAITING; nothing to requeue'
        )
    old_state = t['state']
    old_values = t['values']
    old_version = t['user_attrs'].get('MODEL_VERSION')
    last_op6 = t['op6_lines'][-1] if t['op6_lines'] else None
    new_lines = []
    removed_attrs = 0
    dropped_intermediate = 0
    had_op6 = False
    for i, (line, rec) in enumerate(zip(lines, recs)):
        op = rec.get('op_code')
        if op in (OP_CREATE_TRIAL, OP_SET_TRIAL_STATE_VALUES,
                  OP_SET_TRIAL_PARAM, OP_SET_TRIAL_INTERMEDIATE_VALUE,
                  OP_SET_TRIAL_USER_ATTR, OP_SET_TRIAL_SYSTEM_ATTR) and \
                rec.get('trial_id') == tid:
            if op == OP_SET_TRIAL_USER_ATTR:
                ua = dict(rec.get('user_attr') or {})
                if 'MODEL_VERSION' in ua:
                    ua.pop('MODEL_VERSION')
                    removed_attrs += 1
                    if ua:
                        rec = dict(rec)
                        rec['user_attr'] = ua
                        new_lines.append(dumps_record(rec))
                    continue
            elif op == OP_SET_TRIAL_STATE_VALUES:
                had_op6 = True
                if i != last_op6:
                    continue
                rec = dict(rec)
                rec['state'] = 4  # TrialState.WAITING
                rec['values'] = None
                rec.pop('datetime_complete', None)
                rec.pop('datetime_start', None)
                new_lines.append(dumps_record(rec))
                continue
            elif op == OP_SET_TRIAL_INTERMEDIATE_VALUE:
                dropped_intermediate += 1
                continue
        new_lines.append(line)
    if not had_op6:
        rec = {
            'op_code': OP_SET_TRIAL_STATE_VALUES,
            'worker_id': f'{uuid.uuid4()}-{os.getpid()}',
            'trial_id': tid,
            'state': 4,
            'values': None,
        }
        new_lines.append(dumps_record(rec))
    info = {
        'old_state': old_state,
        'old_values': old_values,
        'old_version': old_version,
        'params': t['params'],
        'grid_id': t['grid_id'],
        'appended_op6': not had_op6,
        'removed_attrs': removed_attrs,
        'dropped_intermediate': dropped_intermediate,
    }
    return new_lines, info


# --------------------------------------------------------------------------- #
# set-result
# --------------------------------------------------------------------------- #
def plan_set_result(lines, recs, trials, tid, value):
    """Return (new_lines, action, datetime_complete)."""
    t = trials[tid]
    op6_lines = t['op6_lines']
    # Match the naive-UTC format existing journal records use.
    now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat(timespec='microseconds')

    if op6_lines:
        # Edit the last result record in place; drop any earlier duplicates.
        keep_line = op6_lines[-1]
        drop_lines = set(op6_lines[:-1])
        new_lines = []
        action = f'updated op6 record (line {keep_line + 1})'
        complete = None
        for i, (line, rec) in enumerate(zip(lines, recs)):
            if i in drop_lines:
                continue
            if i == keep_line:
                rec = dict(rec)
                rec['state'] = 1
                rec['values'] = [value]
                if not rec.get('datetime_complete'):
                    rec['datetime_complete'] = now
                complete = rec['datetime_complete']
                new_lines.append(dumps_record(rec))
            else:
                new_lines.append(line)
        return new_lines, action, complete

    # No op6 yet: append one (replay accepts it while trial is not finished).
    rec = {
        'op_code': OP_SET_TRIAL_STATE_VALUES,
        'worker_id': f'{uuid.uuid4()}-{os.getpid()}',
        'trial_id': tid,
        'state': 1,
        'values': [value],
        'datetime_complete': now,
    }
    return lines + [dumps_record(rec)], 'appended new op6 record', now


# --------------------------------------------------------------------------- #
# verification
# --------------------------------------------------------------------------- #
def verify_structure(lines):
    recs = [json.loads(l) for l in lines]
    n_trials = sum(1 for r in recs if r.get('op_code') == OP_CREATE_TRIAL)
    seen_trials = 0
    for i, rec in enumerate(recs):
        op = rec.get('op_code')
        if op == OP_CREATE_TRIAL:
            seen_trials += 1
        if 'trial_id' in rec and rec['trial_id'] is not None:
            tid = rec['trial_id']
            if not (0 <= tid < n_trials):
                raise JournalError(
                    f'verification failed: line {i + 1} references trial_id={tid}, '
                    f'but journal has {n_trials} trials'
                )
            if tid >= seen_trials:
                raise JournalError(
                    f'verification failed: line {i + 1} references trial_id={tid} '
                    f'before its op4 record'
                )
    return n_trials


def optuna_replay_summary(path):
    """Replay the journal with optuna if importable; return summary or None."""
    try:
        import optuna
        from optuna.storages import JournalStorage
        from optuna.storages.journal import JournalFileBackend
    except Exception:
        return None
    try:
        storage = JournalStorage(JournalFileBackend(file_path=path))
        studies = storage.get_all_studies()
        out = []
        for s in studies:
            trials = storage.get_all_trials(s._study_id, deepcopy=False)
            counts = {}
            for t in trials:
                counts[t.state.name] = counts.get(t.state.name, 0) + 1
            out.append((s.study_name, len(trials), counts))
        return out
    except Exception as e:  # noqa: BLE001
        raise JournalError(f'optuna replay verification failed: {type(e).__name__}: {e}')


def print_replay(summary):
    if summary is None:
        print('verify  : structural OK (optuna not importable here; replay skipped)')
        return
    parts = []
    for name, n, counts in summary:
        c = ', '.join(f'{k}={v}' for k, v in sorted(counts.items()))
        parts.append(f'{name!r}: {n} trials ({c})')
    print('verify  : optuna replay OK - ' + '; '.join(parts))


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def parse_args(argv):
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--dry-run', action='store_true',
                        help='show the plan and verify, do not write the journal')
    common.add_argument('--no-backup', action='store_true',
                        help='do not create <journal>.bak-<timestamp> before writing')
    common.add_argument('--grace', type=float, default=30.0, metavar='SEC',
                        help='seconds before a stale journal lock is broken (default 30)')

    p = argparse.ArgumentParser(
        prog='optuna_journal_ctl.py',
        description='Manually drop a trial or patch a result in an optuna journal.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument('journal',
                   help='path to the .optuna journal, or a bare study name '
                        '(looked up under <repo>/{19_rl,18_rl,17_rl}/optuna)')
    sub = p.add_subparsers(dest='command', required=True)

    p_ls = sub.add_parser('ls', help='list journal trials')
    p_ls.add_argument('--json', action='store_true', help='JSON output')
    p_ls.add_argument('--dict', action='store_true', dest='params_dict',
                      help='print params as a Python dict instead of kwargs')
    p_ls.add_argument('--grace', type=float, default=30.0, metavar='SEC',
                      help='seconds before a stale journal lock is broken (default 30)')

    p_drop = sub.add_parser('drop', parents=[common],
                            help='requeue a launch (trial) for an exact restart retry')
    g = p_drop.add_mutually_exclusive_group(required=True)
    g.add_argument('--trial_id', '--trial-id', type=int, dest='trial_id')
    g.add_argument('--model_version', '--model-version', dest='model_version')
    p_drop.add_argument('--purge', action='store_true',
                        help='physically remove the trial and renumber later trials '
                             '(legacy behaviour; loses exact grid retry)')

    p_set = sub.add_parser('set-result', parents=[common],
                           help='patch a trial result (state=COMPLETE, values=[VALUE])')
    g2 = p_set.add_mutually_exclusive_group(required=True)
    g2.add_argument('--trial_id', '--trial-id', type=int, dest='trial_id')
    g2.add_argument('--model_version', '--model-version', dest='model_version')
    p_set.add_argument('--value', type=float, required=True,
                       help='new decisive metric value')

    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.command == 'set-result' and not math.isfinite(args.value):
            raise JournalError(f'--value must be finite, got {args.value!r}')

        journal = resolve_journal(args.journal)

        if args.command == 'ls':
            print(f'journal : {journal}')
            with journal_lock(journal, grace_period=args.grace):
                _, recs = read_journal(journal)
                trials, _ = scan_journal(recs)
            print_listing(trials, as_json=args.json,
                          params_style='dict' if args.params_dict else 'kwargs')
            return 0

        print(f'journal : {journal}')

        with journal_lock(journal, grace_period=args.grace):
            lines, recs = read_journal(journal)
            trials, _ = scan_journal(recs)
            target = resolve_trial(trials, trial_id=args.trial_id,
                                   model_version=args.model_version)
            print(f'target  : {describe_trial(target)}')

            if args.command == 'drop' and args.purge:
                new_lines, removed, renumbered = plan_drop(lines, recs, trials, target['tid'])
                action = (f'PURGED {removed} record(s) of trial_id={target["tid"]}; '
                          f'renumbered {renumbered} record(s); '
                          f'trials {len(trials)} -> {len(trials) - 1}')
            elif args.command == 'drop':
                new_lines, info = plan_requeue(lines, recs, trials, target['tid'])
                action = (
                    f'requeued trial_id={target["tid"]} as WAITING '
                    f'(was {state_name(info["old_state"])} values={info["old_values"]!r} '
                    f'MODEL_VERSION={info["old_version"]!r}); '
                    f'kept params={info["params"]!r} grid_id={info["grid_id"]!r}'
                )
                if info['appended_op6']:
                    action += '; appended op6 WAITING'
                if info['dropped_intermediate']:
                    action += f'; dropped {info["dropped_intermediate"]} intermediate value(s)'
            else:
                new_lines, action, complete = plan_set_result(
                    lines, recs, trials, target['tid'], args.value)
                action += (f'; new state=COMPLETE values=[{args.value!r}] '
                           f'datetime_complete={complete}')

            # structural + optuna replay verification on a temp candidate
            verify_structure(new_lines)
            tmp = write_journal_atomic(journal, new_lines)
            try:
                summary = optuna_replay_summary(tmp)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise

            print(f'plan    : {action}')
            print_replay(summary)

            if args.dry_run:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                print('dry-run : journal NOT modified')
                return 0

            if not args.no_backup:
                bak = backup_path(journal)
                shutil.copy2(journal, bak)
                print(f'backup  : {bak}')
            replace_file(tmp, journal)
            print('written : journal updated')
            if args.command == 'drop' and not args.purge:
                print('next    : study.ask() will pop this WAITING trial and reuse its '
                      'params/grid_id; restart the study with LAUNCHES_COUNT=1 '
                      '(manual override) to only re-run this launch')
            return 0
    except JournalError as e:
        print(f'ERROR: {e}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
