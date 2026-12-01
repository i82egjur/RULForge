import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
src = Path('/home/regea/rul_lib')
dst = Path('/home/regea/rul_lib-v0.1')
report = dst / 'reports/v0.1'
def git(root, *args):
    return subprocess.check_output(['git', '--no-optional-locks', '-C', str(root), *args])
def entries(root, *args):
    return [os.fsdecode(x) for x in git(root, *args).split(b'\0') if x]
def file_info(path):
    if path.is_symlink():
        return {'link': os.readlink(path)}
    if not path.exists():
        return None
    if not path.is_file():
        raise RuntimeError('Unexpected non-file: {}'.format(path))
    return {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'executable': bool(path.stat().st_mode & 0o111)}
def select(p):
    path = Path(p)
    return (len(path.parts) == 1 and (path.suffix == '.md' or p == 'setup.py') or
            path.parts[0] in {'benchmarks', 'docs', 'rulforge', 'scripts', 'tests', 'tools', 'third_party'}) and (
            path.suffix.lower() not in {'.pt', '.pth', '.ckpt', '.pkl', '.npy', '.npz', '.h5', '.hdf5', '.log', '.pyc'}
            and not {'__pycache__', '_build', 'checkpoints', 'results', '.env', '.aws'} & set(path.parts))
def snapshot():
    tracked = set(entries(src, 'ls-files', '-z'))
    head = set(entries(src, 'ls-tree', '-r', '--name-only', '-z', 'HEAD'))
    new = set(entries(src, 'ls-files', '--others', '--exclude-standard', '-z'))
    selected = set(filter(select, new))
    return dict(branch=git(src, 'symbolic-ref', 'HEAD').decode().strip(),
                head=git(src, 'rev-parse', 'HEAD').decode().strip(),
                index=file_info(src / '.git/index'),
                index_entries=entries(src, 'ls-files', '--stage', '-z'),
                status=entries(src, 'status', '--porcelain=v1', '--untracked-files=all', '-z'),
                excluded_untracked=sorted(new-selected),
                files={p:file_info(src/p) for p in sorted(tracked | head | selected)})
if __name__ == '__main__':
    if sys.argv[1:] in (['verify'], ['verify-copy']):
        original = json.loads((report/'original-snapshot.json').read_text())
        current = snapshot()
        differences = [k for k in original if current[k] != original[k]]
        print('Original snapshot comparison:', differences or 'identical')
        if sys.argv[1:] == ['verify-copy']:
            mismatch = [name for name, info in original['files'].items() if file_info(dst/name) != info]
            print('Worktree copy comparison:', mismatch or 'identical')
            differences.extend(mismatch)
        sys.exit(bool(differences))
    assert not git(dst, 'status', '--porcelain')
    before = snapshot()
    assert git(dst, 'rev-parse', 'HEAD').decode().strip() == before['head']
    assert git(dst, 'symbolic-ref', 'HEAD').decode().strip() == 'refs/heads/v0.1'
    for name, info in before['files'].items():
        target = dst / name
        if file_info(target) == info:
            continue
        if target.is_file() or target.is_symlink():
            target.unlink()
        if info is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src/name, target, follow_symlinks=False)
    assert snapshot() == before, 'Original changed during capture'
    assert all(file_info(dst/path) == info for path, info in before['files'].items()), 'Worktree differs from capture'
    report.mkdir(parents=True)
    (report/'original-snapshot.json').write_text(json.dumps(before, indent=2, sort_keys=True)+'\n')
    Path('/tmp/rulforge-v01-paths').write_bytes(b'\0'.join(os.fsencode(p) for p, info in before['files'].items() if info is not None) + b'\0')
    print('Verified', len(before['files']), 'paths including', sum(info is None for info in before['files'].values()), 'deletions')
    print('Excluded', len(before['excluded_untracked']), 'prior report files.')
