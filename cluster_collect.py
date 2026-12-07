"""Runs ON a cluster login node (piped over ssh by jobs_poll.py); read-only, bounded Slurm queries.

Adapted from cluster-observatory's collect.py (github.com/aditya0shah/cluster-observatory @6289d5a).
Must stay Python 3.6-compatible (Hyak login python is 3.6.8) and stdlib-only. Every command may be missing on some
cluster (Delta has no hyakalloc/hyakstorage): each one degrades to an explicit "unavailable" message, never an error
for the whole snapshot. Prints one JSON object.
"""
import datetime
import getpass
import json
import os
import re
import socket
import subprocess
import sys



def is_held(job):
    # JobHeldUser / JobHeldAdmin / "launch failed requeued held": parked on purpose, not waiting for resources
    return 'held' in (job.get('reason') or '').lower()

def run(args, timeout=18):
    # bytes + explicit utf-8: under LC_ALL=C, py3.6 text mode decodes ascii and dies on hyakalloc's box drawing
    try:
        p = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
    except OSError:
        raise RuntimeError(args[0] + ' unavailable on this cluster')
    except subprocess.TimeoutExpired:
        raise RuntimeError(args[0] + ' timed out after ' + str(timeout) + ' s')
    out = p.stdout.decode('utf-8', 'replace')
    err = p.stderr.decode('utf-8', 'replace').strip()
    if p.returncode:
        raise RuntimeError(err.splitlines()[-1] if err else 'Command failed: ' + args[0])
    return out


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def fields(line):
    return dict(re.findall(r'(?:^|\s)(\w+)=(\S*)', line))


def tres(value, key):
    for item in value.split(','):
        k, _, v = item.partition('=')
        if k == key:
            try:
                return int(v)
            except ValueError:
                return 0
    return 0


def _int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def parse_allocations(output):
    """Parse hyakalloc's account/partition TOTAL, USED and FREE rows."""
    allocations = []
    current = None
    for line in output.splitlines():
        if '│' not in line:
            continue
        cells = [cell.strip() for cell in line.split('│')[1:-1]]
        if len(cells) != 6 or cells[5] not in ('TOTAL', 'USED', 'FREE'):
            continue
        account, partition, cpus, memory, gpus, kind = cells
        if kind == 'TOTAL':
            current = dict(account=account, partition=partition)
            allocations.append(current)
        if current is not None:
            current[kind.lower()] = dict(cpus=_int(cpus), memory=memory, gpus=_int(gpus))
    return [a for a in allocations if all(k in a for k in ('total', 'used', 'free'))]


def parse_checkpoint(output):
    for line in output.splitlines():
        cells = [cell.strip() for cell in line.split('│')[1:-1]]
        if len(cells) == 3 and cells[0] == 'Idle:':
            return dict(cpus=_int(cells[1]), gpus=_int(cells[2]))
    return None


def parse_weirdlab_jobs(records, account_names, nodes):
    """Use allocated TRES, never pending requests or per-node request counts."""
    allowed = set(account_names)
    node_by_name = dict((n['name'], n) for n in nodes)
    jobs = []
    for record in records:
        account = record.get('account', '')
        states = record.get('job_state') or []
        if isinstance(states, str):
            states = [states]
        state = next((s for s in states if s in ('RUNNING', 'COMPLETING', 'SUSPENDED')), None)
        if account not in allowed or not state:
            continue
        allocated = record.get('tres_alloc_str') or ''
        types = {}
        for entry in allocated.split(','):
            key, _, value = entry.partition('=')
            if key.startswith('gres/gpu:') and value.isdigit():
                model = key[len('gres/gpu:'):].upper()
                types[model] = types.get(model, 0) + int(value)
        total = tres(allocated, 'gres/gpu') or sum(types.values())
        if not total:
            continue
        if not types:
            for detail in record.get('gres_detail') or []:
                for model, count in re.findall(r'gpu:([^:(),]+):(\d+)', detail):
                    types[model.upper()] = types.get(model.upper(), 0) + int(count)
        nodelist = record.get('nodes') or ''
        if not types and nodelist in node_by_name:
            match = re.search(r'gpu:([^:(),]+):\d+', node_by_name[nodelist].get('gres', ''))
            if match:
                types[match.group(1).upper()] = total
        if sum(types.values()) != total:
            types = {'UNKNOWN': total}
        jobs.append(dict(id=str(record.get('job_id', '')), user=record.get('user_name') or 'Unknown',
                         name=record.get('name') or '', state=state, account=account,
                         partition=record.get('partition') or '', nodelist=nodelist,
                         gpus=total, gpu_types=types,
                         scope='checkpoint' if account.startswith('ckpt-') else 'account'))
    return jobs


def weirdlab_accounts(accounts):
    return sorted(set(a[0] for a in accounts if a and (a[0] == 'weirdlab' or a[0].endswith('-weirdlab'))))


def weirdlab_activity(accounts, nodes):
    names = weirdlab_accounts(accounts)
    if not names:
        return dict(jobs=[], error=None, accounts=[])
    try:
        result = json.loads(run(['squeue', '--accounts=' + ','.join(names),
                                 '--states=RUNNING,COMPLETING,SUSPENDED', '--json'], 25))
        if result.get('errors'):
            raise RuntimeError('Slurm could not return Weirdlab GPU activity.')
        return dict(jobs=parse_weirdlab_jobs(result.get('jobs', []), names, nodes), error=None, accounts=names)
    except Exception as e:
        return dict(jobs=[], error=str(e), accounts=names)


def parse_my_jobs(output):
    jobs = []
    for line in output.splitlines():
        row = line.split('|')
        if len(row) != 12:
            continue
        job = dict(zip(['id', 'name', 'state', 'partition', 'nodes', 'cpus', 'gres', 'elapsed', 'limit', 'reason',
                        'account', 'nodelist'], row))
        job['nodes'] = _int(job['nodes'])
        job['cpus'] = _int(job['cpus'])
        job['gpus'] = sum(int(x) for x in re.findall(r'(?:^|,)gres/gpu(?::[^:,]+)?:(\d+)', job['gres']))
        jobs.append(job)
    return jobs


def parse_nodes(output):
    nodes = []
    for line in output.splitlines():
        n = fields(line)
        if 'NodeName' not in n:
            continue
        state = n.get('State', 'UNKNOWN')
        usable = not any(x in state for x in ['DOWN', 'DRAIN', 'FAIL', 'MAINT', 'UNKNOWN', 'NOT_RESPONDING',
                                              'POWERED_DOWN', 'POWERING_DOWN', 'INVALID'])
        nodes.append(dict(name=n['NodeName'], partitions=n.get('Partitions', '').split(','), state=state,
                          cpus=_int(n.get('CPUEfctv', n.get('CPUTot', 0))), allocated_cpus=_int(n.get('CPUAlloc', 0)),
                          gpus=tres(n.get('CfgTRES', ''), 'gres/gpu'),
                          allocated_gpus=tres(n.get('AllocTRES', ''), 'gres/gpu'), schedulable=usable,
                          gres=n.get('Gres', ''), memory_mb=_int(n.get('RealMemory', 0))))
    return nodes


def checkpoint_pool(nodes):
    """Free/total GPUs per model on nodes in a ckpt* partition (the node list itself is not shipped)."""
    pool = {}
    for n in nodes:
        if not n['gpus'] or not any(p.startswith('ckpt') for p in n['partitions']):
            continue
        m = re.search(r'gpu:([^:,(]+)', n['gres'])
        model = m.group(1).upper() if m else 'GPU'
        row = pool.setdefault(model, dict(model=model, free=0, total=0))
        row['total'] += n['gpus']
        if n['schedulable']:
            row['free'] += max(0, n['gpus'] - n['allocated_gpus'])
    return sorted(pool.values(), key=lambda r: r['model'])


def snapshot():
    user = getpass.getuser()
    warnings = []
    try:
        jobs = parse_my_jobs(run(['squeue', '-u', user, '-h', '-o', '%i|%j|%T|%P|%D|%C|%b|%M|%l|%R|%a|%N']))
    except Exception as e:
        jobs = []
        warnings.append('squeue: ' + str(e))
    try:
        nodes = parse_nodes(run(['scontrol', 'show', 'nodes', '-o'], 25))
    except Exception as e:
        nodes = []
        warnings.append('scontrol nodes: ' + str(e))
    try:
        accounts = [x.split('|')[:3] for x in run(['sacctmgr', '-n', '-P', 'show', 'assoc', 'where', 'user=' + user,
                                                   'format=Account,Partition,QOS']).splitlines() if x.strip()]
    except Exception as e:
        accounts = []
        warnings.append('sacctmgr: ' + str(e))
    allocations = []
    allocation_error = None
    hyakalloc_raw = ''
    checkpoint = None
    try:
        hyakalloc_raw = run(['hyakalloc', '-u', user], 25)
        allocations = parse_allocations(hyakalloc_raw)
        if not allocations:
            allocation_error = 'No account allocation rows returned by hyakalloc.'
    except Exception as e:
        allocation_error = str(e)
    if allocation_error is None or 'unavailable' not in allocation_error:
        try:
            checkpoint = parse_checkpoint(run(['hyakalloc', '-c'], 25))
        except Exception:
            pass
    try:
        recent = [dict(zip(['id', 'name', 'state', 'elapsed', 'exit_code'], x.split('|')[:5]))
                  for x in run(['sacct', '-X', '-n', '-P', '-u', user, '-S', 'now-1days', '-o',
                                'JobID,JobName%100,State,Elapsed,ExitCode']).splitlines() if x.strip()][-30:]
    except Exception as e:
        recent = []
        warnings.append('sacct: ' + str(e))
    lab_activity = weirdlab_activity(accounts, nodes)
    running = [j for j in jobs if j['state'] in ['RUNNING', 'COMPLETING', 'SUSPENDED']]
    expanded = set()
    for nodelist in set(j['nodelist'] for j in running):
        if nodelist and nodelist != '(null)':
            try:
                expanded.update(run(['scontrol', 'show', 'hostnames', nodelist]).split())
            except Exception:
                expanded.add(nodelist)
    return dict(user=user, host=socket.gethostname(), collected_at=now_iso(),
                accounts=accounts, weirdlab_gpu_activity=lab_activity, allocations=allocations,
                allocation_error=allocation_error, checkpoint=checkpoint, checkpoint_pool=checkpoint_pool(nodes),
                recent=recent, warnings=warnings, hyakalloc_raw=hyakalloc_raw,
                job_accounts=dict((j['id'], [j['account'], j['cpus'], j['gpus']]) for j in jobs),
                usage=dict(nodes=len(expanded), cpus=sum(j['cpus'] for j in running),
                           gpus=sum(j['gpus'] for j in running), running=len(running),
                           pending=sum(j['state'] == 'PENDING' and not is_held(j) for j in jobs),
                           held=sum(j['state'] == 'PENDING' and is_held(j) for j in jobs)))


def storage(extra_paths=()):
    reports = []
    for command in [['hyakstorage'], ['quota', '-s'], ['quota']]:
        try:
            out = run(command, 55)
            if not out.strip():
                raise RuntimeError('no output')
            reports.append({'command': ' '.join(command), 'output': out})
            break
        except Exception as e:
            reports.append({'command': ' '.join(command), 'error': str(e)})
    # Filesystem capacity, not the user's usage or quota.
    paths = [os.path.expanduser('~')] + [p for p in extra_paths if os.path.isdir(p)]
    try:
        reports.append({'command': 'df -h (filesystem-wide capacity)', 'output': run(['df', '-h'] + paths)})
    except Exception as e:
        reports.append({'command': 'df -h (filesystem-wide capacity)', 'error': str(e)})
    return dict(collected_at=now_iso(), reports=reports)


if __name__ == '__main__':
    try:
        if '--storage' in sys.argv:
            extra = sys.argv[sys.argv.index('--storage') + 1:]
            print(json.dumps(storage(extra)))
        else:
            print(json.dumps(snapshot()))
    except Exception as e:
        print(json.dumps({'error': '%s: %s' % (type(e).__name__, e)}))
        sys.exit(1)
