"""Progress evidence derived exclusively from previous commands and their feedback."""
import re
import shlex

_SEARCH = re.compile(r'^\s*(?:cd\s+\S+\s*&&\s*)?(?:git\s+)?(?:grep|rg|egrep|fgrep)\s+')
_ARG_FLAGS = {'-A','-B','-C','-m','-g','--glob','--include','--exclude',
              '--exclude-dir','--after-context','--before-context','--context','--max-count'}
_PATH = re.compile(r'(?:[\w.-]+/)+[\w.-]+\.py\b')
_TEST = re.compile(r'(?:^|/)(?:tests?|test_[^/]+\.py)(?:/|$)')

def search_target(cmd):
    """Keep the first search term across path, context and pipeline variations."""
    match = _SEARCH.match(cmd)
    if not match:
        return ''
    try:
        args = shlex.shlex(cmd[match.end():], posix=True, punctuation_chars='|;&')
        args.whitespace_split = True
        args.commenters = ''
        for word in args:
            if word in _ARG_FLAGS:
                next(args, None)
            elif word in ('-e','--regexp','--'):
                return (next(args, '') or '').strip().casefold()[:160]
            elif word.startswith('--regexp='):
                return word.partition('=')[2].casefold()[:160]
            elif not word.startswith('-'):
                return word.strip().casefold()[:160]
    except ValueError:
        pass
    return ''

def touches_source(cmd):
    return any(not _TEST.search(p) for p in _PATH.findall(cmd))

def progress_loop(events):
    """Require repeated feedback, stop counting at a change or verification."""
    if not events or not events[-1].inspect or events[-1].env or events[-1].pack:
        return ''
    reads=[]
    for e in reversed(events[-12:]):
        if e.change or e.pack or (e.run and not e.inspect):
            break
        if e.inspect and not e.env:
            reads.append(e)
    key=events[-1].target
    if key:
        hits=[e.result for e in reads if e.target==key]
        if (len(hits)>=4 and len(set(hits[:4]))<=2) or (len(hits)>=3 and len(set(hits[:3]))==1):
            return 'search_plateau'
    results=[e.result for e in reads]
    if len(results)>=8 and results.count(results[0])>=3 and len(set(results))<=len(results)//2:
        return 'read_plateau'
    return ''
