#!/usr/bin/python3
"""Rank native rg records before downstream consumers; stdlib-only sandbox helper.

Unsupported modes pass through unchanged. Ranks come from document searches
already executed for the same question.
"""
from __future__ import annotations
import base64
import json
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess
import sys

SHORT = {
    'i': 'ignore-case', 's': 'case-sensitive', 'S': 'smart-case', 'F': 'fixed-strings',
    'w': 'word-regexp', 'x': 'line-regexp', 'v': 'invert-match', 'P': 'pcre2',
    'n': 'line-number', 'N': 'no-line-number', 'H': 'with-filename', 'I': 'no-filename',
    'l': 'files-with-matches', 'c': 'count', 'o': 'only-matching', 'q': 'quiet',
    'U': 'multiline', 'u': 'unrestricted', 'L': 'follow', 'a': 'text',
    '0': 'null', 'z': 'search-zip', 'h': 'help', 'V': 'version',
    'e': 'regexp', 'f': 'file', 'g': 'glob', 't': 'type', 'T': 'type-not',
    'A': 'after-context', 'B': 'before-context', 'C': 'context', 'm': 'max-count',
    'j': 'threads', 'r': 'replace', 'M': 'max-columns', 'E': 'encoding',
}
VALUES = set('regexp file glob iglob type type-not after-context before-context context max-count threads replace max-columns encoding color colors sort sortr engine ignore-file max-depth max-filesize context-separator field-match-separator field-context-separator path-separator'.split())
FLAGS = set(SHORT.values()) | set('json files-without-match count-matches include-zero column no-column heading no-heading hidden no-hidden follow no-follow no-ignore no-ignore-vcs no-ignore-parent no-ignore-global no-ignore-dot no-ignore-exclude ignore-case case-sensitive smart-case fixed-strings word-regexp line-regexp invert-match pcre2 no-pcre2 line-number no-line-number with-filename no-filename files-with-matches count only-matching quiet multiline multiline-dotall unrestricted text null null-data search-zip help version stats no-stats no-messages messages no-mmap mmap no-unicode unicode crlf no-crlf trim no-trim byte-offset line-buffered block-buffered files sort-files'.split())
UNSUPPORTED = set('quiet help version files sort sortr sort-files stats byte-offset null null-data search-zip replace max-columns context-separator field-match-separator field-context-separator path-separator multiline multiline-dotall crlf trim'.split())


def parse_args(argv):
    """Parse options only; matching is always performed by the native rg binary."""
    opts, positional, seen = [], [], {}
    i = 0
    while i < len(argv):
        arg = argv[i]; i += 1
        if arg == '--':
            positional.extend(argv[i:]); break
        if arg.startswith('--'):
            name, eq, value = arg[2:].partition('=')
            if name not in FLAGS and name not in VALUES:
                raise ValueError('unsupported_option:' + name)
            if name in VALUES:
                if not eq:
                    if i >= len(argv): raise ValueError('missing_option_value')
                    value = argv[i]; i += 1
                opts.extend(['--' + name, value]); seen[name] = value
            else:
                if eq: raise ValueError('unexpected_option_value')
                opts.append('--' + name); seen[name] = True
        elif arg.startswith('-') and arg != '-':
            tail = arg[1:]
            while tail:
                letter, tail = tail[0], tail[1:]
                if letter not in SHORT: raise ValueError('unsupported_short_option:' + letter)
                name = SHORT[letter]
                if name in VALUES:
                    if tail: value, tail = tail, ''
                    else:
                        if i >= len(argv): raise ValueError('missing_option_value')
                        value = argv[i]; i += 1
                    opts.extend(['--' + name, value]); seen[name] = value
                else:
                    opts.append('--' + name); seen[name] = True
        else:
            positional.append(arg)
    if not any(k in seen for k in ['regexp', 'file']) and positional:
        opts.extend(['--regexp', positional.pop(0)])
    return opts, positional, seen


def normalized(path):
    # rg emits paths relative to its current directory, while search records
    # ranks relative to the fixed QA workspace. Never use cwd as the rank root.
    root = Path(os.environ['RISE_RANK_WORKSPACE'])
    absolute = Path(os.path.abspath(path))
    try: return absolute.relative_to(root).as_posix()
    except ValueError: return absolute.as_posix()


def rankings():
    return json.loads(Path(os.environ['RISE_RANK_FILE']).read_text())['best_rank']


def rank_key(path, ranks):
    rel = normalized(path)
    return ranks.get(rel, 10**12), rel


def write_bytes(stdout, stderr=b''):
    if stderr:
        sys.stderr.buffer.write(stderr); sys.stderr.buffer.flush()
    try:
        sys.stdout.buffer.write(stdout); sys.stdout.buffer.flush()
    except BrokenPipeError:
        # The downstream consumer has read enough. Prevent a failed flush at exit.
        with open(os.devnull, 'wb') as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())


def passthrough(argv):
    p = subprocess.run([os.environ['RISE_RG_REAL'], *argv], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    write_bytes(p.stdout, p.stderr)
    return p.returncode


def decode_field(value):
    if 'text' in value: return value['text'].encode('utf-8')
    return base64.b64decode(value['bytes'])


def render_groups(groups, opts, seen, paths):
    line_number, with_filename, column, heading = False, None, False, False
    for option in opts:
        if option == '--line-number': line_number = True
        elif option == '--no-line-number': line_number = False
        elif option == '--with-filename': with_filename = True
        elif option == '--no-filename': with_filename = False
        elif option == '--column': column = True; line_number = True
        elif option == '--no-column': column = False
        elif option == '--heading': heading = True
        elif option == '--no-heading': heading = False
    if with_filename is None:
        with_filename = not (len(paths) == 1 and Path(paths[0]).is_file())
    context = any(int(seen.get(k, 0)) > 0 for k in ['before-context', 'after-context', 'context'])
    only = 'only-matching' in seen
    rendered = []
    for path, records in groups:
        chunk = bytearray(); previous_line = None
        if heading and with_filename: chunk.extend(path.encode('utf-8', 'surrogateescape') + b'\n')
        for record in records:
            typ = record['type']
            if typ not in ('match', 'context'): continue
            data = record['data']; number = data['line_number']; raw = decode_field(data['lines'])
            subs = data.get('submatches', [])
            if context and previous_line is not None and number > previous_line + 1:
                chunk.extend(b'--\n')
            sep = b':' if typ == 'match' else b'-'
            def prefix(col):
                fields = []
                if with_filename and not heading: fields.append(path.encode('utf-8', 'surrogateescape'))
                if line_number: fields.append(str(number).encode())
                if column: fields.append(str(col).encode())
                return sep.join(fields) + (sep if fields else b'')
            if only:
                for sub in subs:
                    chunk.extend(prefix(sub['start'] + 1) + raw[sub['start']:sub['end']] + b'\n')
            else:
                col = (subs[0]['start'] + 1) if subs else 1
                chunk.extend(prefix(col) + raw.rstrip(b'\n') + b'\n')
            previous_line = number + max(0, raw.count(b'\n') - 1)
        rendered.append((path, bytes(chunk)))
    separator = b'\n' if heading else (b'--\n' if context else b'')
    return rendered, separator


def rg_main(argv):
    try: opts, paths, seen = parse_args(argv)
    except ValueError: return passthrough(argv)
    if UNSUPPORTED.intersection(seen): return passthrough(argv)
    if seen.get('color', 'never') not in ('never', 'auto') or 'colors' in seen:
        return passthrough(argv)
    if '-' in paths or (not paths and (stat.S_ISFIFO(os.fstat(0).st_mode) or stat.S_ISREG(os.fstat(0).st_mode))):
        return passthrough(argv)
    ranks = rankings(); real = os.environ['RISE_RG_REAL']
    modes = {'files-with-matches', 'files-without-match', 'count', 'count-matches'}
    tail = b''
    if modes.intersection(seen):
        if 'json' in seen: return passthrough(argv)
        # Have native rg render counts and filenames, preserving all matching semantics.
        forced = [x for x in opts if x not in ('--with-filename', '--no-filename')]
        p = subprocess.run([real, *forced, '--with-filename', '--', *paths], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        blocks=[]
        lists = 'files-with-matches' in seen or 'files-without-match' in seen
        show_path = True
        if not lists:
            show_path = not (len(paths)==1 and Path(paths[0]).is_file())
            for x in opts:
                if x=='--with-filename': show_path=True
                elif x=='--no-filename': show_path=False
        for row in p.stdout.splitlines(keepends=True):
            if lists: path=row.rstrip(b'\n').decode('utf-8', 'surrogateescape'); value=row
            else:
                left, sep, value=row.rpartition(b':')
                if not sep: return passthrough(argv)
                path=left.decode('utf-8', 'surrogateescape')
                if show_path: value=row
            blocks.append((path,value))
        separator=b''
    else:
        p = subprocess.run([real, *opts, '--json', '--', *paths], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        groups=[]; summaries=[]; current=None
        try:
            for line in p.stdout.splitlines():
                e=json.loads(line); kind=e['type']
                if kind=='begin':
                    path=decode_field(e['data']['path']).decode('utf-8', 'surrogateescape')
                    current=(path,[]); groups.append(current)
                if kind=='summary': summaries.append(e)
                elif current is not None: current[1].append(e)
            if 'json' in seen:
                blocks=[(path,b''.join(json.dumps(e,ensure_ascii=False,separators=(',',':')).encode()+b'\n' for e in records)) for path,records in groups]
                separator=b''
            else: blocks,separator=render_groups(groups,opts,seen,paths)
        except (ValueError, KeyError, TypeError):
            return passthrough(argv)
        if 'json' in seen:
            tail=b''.join(json.dumps(e,ensure_ascii=False,separators=(',',':')).encode()+b'\n' for e in summaries)
    ordered=sorted(blocks,key=lambda item:rank_key(item[0],ranks))
    write_bytes(separator.join(v for _,v in ordered) + tail, p.stderr)
    return p.returncode


def simple_commands(text):
    """Deliberately narrow grammar. This is recognition, not a general shell parser."""
    if any(x in text for x in ['`','$(','\n']): return False
    clean=re.sub(r'2\s*>\s*/dev/null','',text)
    try:
        lexer=shlex.shlex(clean,posix=True,punctuation_chars=';|&<>()');lexer.whitespace_split=True;lexer.commenters=''
        tokens=list(lexer)
    except ValueError: return False
    if any(t in {'&&','||','&','<','>','>>','(',')','<<'} for t in tokens): return False
    commands=[];current=[]
    for t in tokens:
        if t in (';','|'):
            if not current: return False
            commands.append(current);current=[]
        else: current.append(t)
    if current: commands.append(current)
    if not commands or any(c[0] not in {'rg','head','echo','printf','sed','cat'} for c in commands): return False
    return commands


def prepare_loop(command):
    """Recognize one pure per-file loop and keep its outer head literally intact."""
    match=re.fullmatch(r'\s*for\s+([A-Za-z_][A-Za-z_0-9]*)\s+in\s+(.*?)\s*;\s*do\s+(.*?)\s*;\s*done\b(.*)',command,re.S)
    if not match: return command
    var,words,body,suffix=match.groups()
    if var in {'PATH','HOME','TMPDIR','SHELL','IFS','BASH_ENV','ENV','PYTHONPATH','LD_PRELOAD'}:
        return command
    if re.search(r'--sort(?:\b|-files)|--sortr\b',command): return command
    commands=simple_commands(body)
    if not commands or sum(c[0]=='rg' for c in commands)!=1: return command
    ref=re.compile(r'\$(?:'+re.escape(var)+r'\b|\{'+re.escape(var)+r'\})')
    for c in commands:
        if c[0] in {'rg','sed','cat'} and not any(ref.search(x) for x in c[1:]):
            return command
        if c[0]=='rg':
            try: _,body_paths,_=parse_args(c[1:])
            except ValueError: return command
            if len(body_paths)!=1 or body_paths[0] not in ('$'+var,'${'+var+'}'):
                return command
        elif c[0] in {'sed','cat'}:
            if c[-1] not in ('$'+var,'${'+var+'}') or sum(ref.search(x) is not None for x in c[1:])!=1:
                return command
    remaining=ref.sub('',body)
    if '$' in remaining: return command
    if re.search(r'(^|\s)(if|then|else|fi|for|while|do|done)(\s|$)',body): return command
    # Literal paths/globs, or a single read-only rg path-list substitution.
    if words.startswith('$(') and words.endswith(')'):
        inner=simple_commands(words[2:-1])
        if not inner or inner[0][0]!='rg' or not any(x in inner[0] for x in ['-l','--files-with-matches']):
            return command
    elif any(x in words for x in ['$','`',';','|','<','>','&','\n','(',')']):
        return command
    if not re.fullmatch(r'\s*(?:2\s*>\s*/dev/null\s*)?(?:\|\s*head(?:\s+(?:-\d+|-[nc]\s*\d+|--(?:lines|bytes)(?:=|\s+)\d+))*\s*)?',suffix):
        return command
    payload=base64.urlsafe_b64encode(json.dumps(dict(var=var,words=words,body=body)).encode()).decode()
    return 'rise-ranked-loop '+shlex.quote(payload)+suffix


def loop_main(payload):
    spec=json.loads(base64.urlsafe_b64decode(payload));var=spec['var'];words=spec['words'];body=spec['body']
    expand='for '+var+' in '+words+'; do printf \'%s\\0\' "$'+var+'"; done'
    expanded=subprocess.run(['/bin/bash','-c',expand],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    names=[x.decode('utf-8','surrogateescape') for x in expanded.stdout.split(b'\0') if x]
    blocks=[];errors=bytearray(expanded.stderr);code=expanded.returncode
    for name in names:
        env=os.environ.copy();env[var]=name
        p=subprocess.run(['/bin/bash','-c',body],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        blocks.append((name,p.stdout));errors.extend(p.stderr);code=p.returncode
    ranks=rankings();ordered=sorted(blocks,key=lambda item:rank_key(item[0],ranks))
    write_bytes(b''.join(v for _, v in ordered), bytes(errors))
    return code


if __name__=='__main__':
    if 'loop' in Path(sys.argv[0]).name: result=loop_main(sys.argv[1])
    else: result=rg_main(sys.argv[1:])
    raise SystemExit(result)
