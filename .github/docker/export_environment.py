"""Isolate vendor packages and export build evidence for the PPU runtime."""

import hashlib
import importlib.metadata as md
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path('/opt/ppu-ci-venv/ppu-dependencies')

EXPORT = Path('/exports')
VENV = Path('/opt/ppu-ci-venv')


def copy(source, destination):
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, destination, symlinks=False, dirs_exist_ok=True)
    else:
        shutil.copy2(source.resolve(strict=True), destination)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_reports(paths):
    """Verify raw PPU/bootstrap installation receipts."""
    from packaging.requirements import Requirement

    for path in paths:
        report = json.loads(Path(path).read_text())
        if report.get('version') != '1' or not isinstance(report.get('install'), list):
            raise RuntimeError('Invalid package installation report')
        for item in report['install']:
            url = urlsplit(item['download_info']['url'])
            if (
                item.get('is_direct') is not False
                or url.scheme != 'https'
                or url.hostname != 'pkg.flytiger-eco.com'
                or url.port not in (None, 443)
                or url.username is not None
                or url.password is not None
            ):
                raise RuntimeError('Package download bypassed the fixed package index')
            for requirement in item['metadata'].get('requires_dist', []):
                if Requirement(requirement).url is not None:
                    raise RuntimeError('Transitive dependency URL bypasses the fixed package index')


def vendor_bytes(base):
    return {
        path.relative_to(base).as_posix(): sha256(path)
        for name in ('torch', 'triton')
        for path in sorted((base / name).rglob('*'))
        if path.is_file() and path.suffix != '.pyc'
    }


def isolate():
    base = Path(sysconfig.get_path('purelib'))
    packages = {item.metadata['Name']: item.version for item in md.distributions()}
    subprocess.run([sys.executable, '-m', 'venv', '--copies', str(VENV)], check=True)
    destination = VENV / 'lib/python3.12/site-packages'
    Path('/build/vendor-bytes.json').write_text(json.dumps(vendor_bytes(base), sort_keys=True))
    for item in base.iterdir():
        if item.suffix == '.pth' or item.name.startswith(('pip', 'setuptools', '_distutils_hack')):
            continue
        copy(item, destination / item.name)
    for path in (VENV / 'bin').iterdir():
        if path.is_symlink():
            content = path.resolve(strict=True)
            path.unlink()
            copy(content, path)
    for distribution in md.distributions():
        for entry in distribution.entry_points:
            if entry.group != 'console_scripts':
                continue
            if not re.fullmatch(r'[A-Za-z0-9_.-]+', entry.name):
                raise RuntimeError('Invalid vendor console script name')
            module, symbol = entry.value.split(':', 1)
            symbol = symbol.split('[', 1)[0].strip()
            script = VENV / 'bin' / entry.name
            script.write_text(
                f'#!{VENV}/bin/python\nimport importlib, sys\n'
                f'function = importlib.import_module({module!r})\n'
                f'for part in {symbol!r}.split("."): function = getattr(function, part)\n'
                'sys.exit(function())\n'
            )
            script.chmod(0o755)
    Path('/build/base-packages.json').write_text(json.dumps(packages, sort_keys=True))


def runtime():
    verify_reports(
        Path('/build') / name
        for name in (
            'packaging-install.json',
            'build-tools-install.json',
            'functional-package-install.json',
        )
    )
    site = Path(sysconfig.get_path('purelib'))
    if vendor_bytes(site) != json.loads(Path('/build/vendor-bytes.json').read_text()):
        raise RuntimeError('Dockerfile build changed vendor Torch or Triton bytes')
    for name in (
        'constraints.txt',
        'ppu-requirements.txt',
        'test-requirements.txt',
        'functional-package-install.json',
        'compatibility-patches.json',
        'base-packages.json',
        'vendor-bytes.json',
        'packaging-install.json',
        'build-tools-install.json',
        'source-package-install.json',
    ):
        copy(Path('/build') / name, EXPORT / name)
    (EXPORT / 'installed-packages.json').write_text(
        json.dumps(
            [
                {'name': item.metadata['Name'], 'version': item.version}
                for item in md.distributions()
            ],
            sort_keys=True,
        )
    )
    tools = EXPORT / 'functional-tools'
    for source in (VENV / 'bin/yq', Path('/usr/bin/envsubst')):
        copy(source, tools / source.name)


def run(*args, root=ROOT):
    env = dict(os.environ, UV_PROJECT_ENVIRONMENT=sys.prefix, UV_PYTHON_DOWNLOADS='never')
    env.pop('UV_NO_SYNC', None)
    subprocess.run(['uv', *args], cwd=root, env=env, check=True)


def selection(profile):
    return ['--no-default-groups'] + [
        value
        for key, flag in (('extras', '--extra'), ('groups', '--group'))
        for name in profile['tools'][key]
        for value in (flag, name)
    ]


def select_roots(project, profile, requirement, canonical):
    """Limit universal resolution to the roots actually installed on PPU."""
    package = project['project']
    extras = package['optional-dependencies']
    groups = project['dependency-groups']
    selected = {'extra': set(), 'group': set()}
    todo = [('extra', name) for name in profile['tools']['extras']]
    todo.extend(('group', name) for name in profile['tools']['groups'])

    def follow(entries):
        for entry in entries:
            if isinstance(entry, str):
                dep = requirement(entry)
                if canonical(dep.name) == canonical(package['name']):
                    todo.extend(('extra', name) for name in dep.extras)
            else:
                todo.append(('group', entry['include-group']))

    follow(package.get('dependencies', []))
    while todo:
        kind, name = todo.pop()
        if name in selected[kind]:
            continue
        table = extras if kind == 'extra' else groups
        if name not in table:
            raise ValueError(f'Missing selected PPU {kind}: {name}')
        selected[kind].add(name)
        follow(table[name])

    for kind, table in (('extra', extras), ('group', groups)):
        for name in list(table):
            if name not in selected[kind]:
                del table[name]
    # selection() explicitly passes --no-default-groups. Do not leave references
    # to a removed default group such as linting in the virtual project.
    project['tool']['uv']['default-groups'] = []


def prepare(upstream, profile_path, root=ROOT):
    import tomlkit
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name as canonical

    root.mkdir(parents=True, exist_ok=True)
    profile = tomllib.loads(profile_path.read_text())
    project = tomlkit.parse((upstream / 'pyproject.toml').read_text())
    pins = profile['versions']
    uv = project['tool']['uv']
    # A virtual projection needs no source checkout to evaluate setuptools' dynamic version.
    # This root is never installed; the real MCore wheel retains its source version.
    project['project']['version'] = '0'
    project['project'].pop('dynamic', None)
    project['project'].pop('readme', None)
    project.pop('build-system', None)
    project['tool'].pop('setuptools', None)
    uv['package'] = False
    project['project']['requires-python'] = '==3.12.*'
    uv['environments'] = ["sys_platform == 'linux' and platform_machine == 'x86_64'"]
    excluded = set(profile['adaptation']['exclude'])
    uv['exclude-dependencies'] = sorted(excluded)
    uv['override-dependencies'] = [
        r for r in uv.get('override-dependencies', []) if canonical(Requirement(r).name) not in pins
    ] + [f'{name}=={version}' for name, version in pins.items()]
    uv['constraint-dependencies'] = (
        list(uv.get('constraint-dependencies', []))
        + profile['adaptation']['constraints']
        + profile['ci']['constraints']
    )
    groups = project['dependency-groups']
    groups['ppu'] = [f'{name}=={version}' for name, version in pins.items()]
    groups['ppu-ci-support'] = profile['ci']['requirements'] + profile['tools']['requirements']
    select_roots(project, profile, Requirement, canonical)
    # The excluded CUDA implementations must not introduce alternate package services.
    sources = {
        canonical(n): s
        for n, s in uv.get('sources', {}).items()
        if canonical(n) not in excluded | pins.keys()
    }
    uv['sources'] = sources
    uv['index'] = [
        {'name': 'pypi', 'url': profile['adaptation']['pypi-index'], 'default': True},
        {'name': 'ppu', 'url': profile['adaptation']['ppu-index'], 'explicit': True},
    ]
    metadata = [m for m in uv.get('dependency-metadata', []) if canonical(m['name']) not in pins]
    for name, version in pins.items():
        dist = md.distribution(name)
        if dist.version != version:
            raise ValueError(f'PPU package mismatch: {name}: {dist.version} != {version}')
        uv['sources'][name] = {'index': 'ppu'}
        entry = {
            'name': name,
            'version': version,
            'requires-dist': dist.requires or [],
            'provides-extra': dist.metadata.get_all('Provides-Extra') or [],
        }
        if dist.metadata.get('Requires-Python'):
            entry['requires-python'] = dist.metadata['Requires-Python']
        metadata.append(entry)
    uv['dependency-metadata'] = metadata
    (root / 'pyproject.toml').write_text(tomlkit.dumps(project))
    shutil.copy(upstream / 'uv.lock', root / 'uv.lock')
    shutil.copy(profile_path, root / 'profile.toml')
    proxy = {
        'preview-features': ['proxy-index'],
        'link-mode': 'copy',
        'index': [{'name': 'pypi', 'url': profile['adaptation']['pypi-index'], 'default': True}],
        'proxy-index': [
            {
                'name': 'flytiger',
                'proxy-for': 'pypi',
                'url': profile['adaptation']['ppu-index'],
                'artifact-base-url': profile['adaptation']['proxy-artifact-base'],
            }
        ],
    }
    (root / 'download.toml').write_text(tomlkit.dumps(proxy))


def check():
    profile = tomllib.loads((ROOT / 'profile.toml').read_text())
    run('lock', '--check', '--offline')
    # The real MCore wheel is installed separately after this virtual dependency project.
    run(
        'sync',
        '--check',
        '--frozen',
        '--offline',
        '--inexact',
        '--no-install-project',
        *selection(profile),
    )


def install():
    profile = tomllib.loads((ROOT / 'profile.toml').read_text())
    run('lock')
    run('lock', '--check', '--offline')
    args = selection(profile)
    run(
        'export',
        '--locked',
        '--no-emit-project',
        '--no-hashes',
        *args,
        '-o',
        '/build/test-requirements.txt',
    )
    # Frozen installation keeps PyPI lock identity while downloading hash-checked mirror bytes.
    run(
        'sync',
        '--frozen',
        '--config-file',
        str(ROOT / 'download.toml'),
        '--no-install-project',
        *args,
    )
    (Path('/build/constraints.txt')).write_text(
        '\n'.join(f'{d.metadata["Name"]}=={d.version}' for d in md.distributions()) + '\n'
    )
    check()


if __name__ == '__main__':
    {
        'isolate': isolate,
        'control': lambda: verify_reports(['/build/control-install.json']),
        'runtime': runtime,
        'prepare': lambda: prepare(Path('/build'), Path('/build/ppu-dependencies.toml')),
        'install': install,
        'check': check,
    }[sys.argv[1]]()
