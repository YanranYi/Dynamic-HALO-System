"""Tests for llm_instruct: schema validation, fallback, and the HTTP call (mocked)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm_instruct as li   # noqa: E402

FAILS = 0


def check(cond, msg):
    global FAILS
    print(('  [PASS] ' if cond else '  [FAIL] ') + msg)
    FAILS += 0 if cond else 1


def fake(reply, calls=None):
    def _post(url, headers, body, timeout):
        if calls is not None:
            calls.append((url, headers, body))
        if isinstance(reply, Exception):
            raise reply
        return {'choices': [{'message': {'content': reply}}]}
    return _post


def main():
    os.environ.pop('LLM_API_KEY', None)
    os.environ.pop('DASHSCOPE_API_KEY', None)
    os.environ.pop('LLM_BASE_URL', None)
    os.environ.pop('LLM_MODEL', None)
    os.environ['HALO_LLM'] = 'deepseek'
    os.environ.pop('DEEPSEEK_API_KEY', None)

    # no key -> rules, says so
    p = li.parse_llm('find a car')
    check(p['source'] == 'rules' and 'API key' in p['note'] and p['objects'] == ['car'],
          'no key: falls back to rules')

    os.environ['DEEPSEEK_API_KEY'] = 'sk-test'
    calls = []
    li._post = fake(json.dumps({'objects': ['vehicles'], 'predicate': 'collide',
                                'motion': 'moving', 'anchor': None}), calls)
    p = li.parse_llm('are any two vehicles about to hit each other?')
    check(p['source'] == 'llm' and p['mode'] == 'dynamic' and p['predicate'] == 'collide'
          and p['objects'] == ['vehicle'], 'collide paraphrase parsed by LLM')
    url, headers, body = calls[0]
    check(url == 'https://api.deepseek.com/chat/completions'
          and headers['Authorization'] == 'Bearer sk-test' and body['temperature'] == 0
          and body['messages'][1]['content'].startswith('are any'),
          'request goes to the deepseek endpoint with the key and the sentence')

    li._post = fake('```json\n{"objects": ["car"], "predicate": null, "motion": "static", '
                    '"anchor": null}\n```')
    p = li.parse_llm('show me every car that is not moving')
    check(p['mode'] == 'find' and p['motion'] == 'static', 'markdown-wrapped JSON, negation kept')

    li._post = fake(json.dumps({'objects': ['trucks'], 'predicate': None, 'motion': 'static',
                                'anchor': 'stadium'}))
    p = li.parse_llm('any trucks parked near the stadium?')
    check(p['objects'] == ['truck'] and p['predicate'] is None and p['anchor'] == 'stadium'
          and '空间关系' in p['note'], 'landmark goes to anchor, not the near predicate')

    li._post = fake(json.dumps({'objects': [], 'predicate': 'follow', 'motion': 'moving'}))
    p = li.parse_llm('is anyone tailgating?')
    check(p['predicate'] == 'follow' and p['objects'] == ['car'], 'relation without object -> car')

    li._post = fake(json.dumps({'objects': ['car'], 'predicate': 'explode', 'motion': 'any'}))
    p = li.parse_llm('find where 2 cars may collide')
    check(p['source'] == 'rules' and 'LLM 失败' in p['note'] and p['predicate'] == 'collide',
          'invalid predicate -> rules fallback')

    li._post = fake(TimeoutError('timed out'))
    p = li.parse_llm('find a car')
    check(p['source'] == 'rules' and 'TimeoutError' in p['note'], 'timeout -> rules fallback')

    li._post = fake('not json at all')
    p = li.parse_llm('find a car')
    check(p['source'] == 'rules', 'garbage reply -> rules fallback')

    os.environ['HALO_LLM'] = 'qwen'
    os.environ.pop('DEEPSEEK_API_KEY')
    os.environ['DASHSCOPE_API_KEY'] = 'sk-q'
    calls = []
    li._post = fake(json.dumps({'objects': ['bus'], 'predicate': None, 'motion': 'moving'}), calls)
    p = li.parse_llm('看看路上开着的公交车')
    check(calls[0][0].startswith('https://dashscope-intl.aliyuncs.com') and
          calls[0][2]['model'] == 'qwen-plus' and p['objects'] == ['bus'], 'qwen provider')

    # downstream contract: same keys as instruct.parse
    import instruct
    base = set(instruct.parse('find a car'))
    check(base <= set(p), 'LLM result has every key instruct.parse() has')

    # the compare table: rules alone get the paraphrases / negations wrong
    os.environ.pop('DASHSCOPE_API_KEY')
    nr, nl = li.compare()
    check(nr == 7 and nl == 0, f'rules-only score on the demo set is 7/12 (got {nr})')

    # track_live accepts --llm
    import test_ros
    test_ros.install_fake_ros()
    import track_live
    a = track_live.parse(['--instruct', 'find a car', '--llm'])
    check(a.llm and a.predicate == 'none' and a.find == 'any', 'track_live --llm wired')

    print('FAILS', FAILS)
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
