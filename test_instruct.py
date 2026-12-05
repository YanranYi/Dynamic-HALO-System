#!/usr/bin/env python3
"""Tests for the instruction parser.  Usage: python3 test_instruct.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import instruct  # noqa: E402

FAILS = []


def check(name, ok, detail=''):
    print(f'  [{"PASS" if ok else "FAIL"}] {name}' + (f'   ({detail})' if detail else ''))
    if not ok:
        FAILS.append(name)


def case(text, mode, objects, predicate):
    p = instruct.parse(text)
    ok = p['mode'] == mode and p['objects'] == objects and p['predicate'] == predicate
    check(f'"{text}"', ok, f'{p["mode"]} {p["objects"]} {p["predicate"]}')
    return p


def main():
    print('test_instruct')
    case('find where 2 cars may collide', 'dynamic', ['car'], 'collide')
    case('keep an eye on all situations where two cars may collide',
         'dynamic', ['car'], 'collide')
    case('watch for trucks near pedestrians', 'dynamic', ['truck', 'pedestrian'], 'near')
    case('is any bus following a truck', 'dynamic', ['bus', 'truck'], 'follow')
    case('find vehicles crashing into each other', 'dynamic', ['vehicle'], 'collide')
    case('找出两辆车可能相撞的地方', 'dynamic', ['car'], 'collide')
    case('盯住互相接近的汽车', 'dynamic', ['car'], 'near')
    case('find a helipad', 'find', ['helipad'], None)
    case('find somewhere to have a picnic', 'find', [], None)
    case('the white car is parked', 'find', ['car'], None)   # 'hit' inside 'white' must not fire
    p = case('watch for things about to collide', 'dynamic', ['car'], 'collide')
    check('认不出对象时默认 car 并在 note 里说明', '没认出对象词' in p['note'])

    print('\n[find: 一条指令动静都找, 运动词只缩小范围]')
    for text, motion in (('find a car', 'any'), ('find cars', 'any'),
                         ('find a moving car', 'moving'), ('locate driving vehicles', 'moving'),
                         ('find parked cars', 'static'), ('find a stationary truck', 'static'),
                         ('找到所有的车', 'any'), ('找在开的车', 'moving'), ('找停着的车', 'static')):
        p = instruct.parse(text)
        check(f'"{text}" -> find, {motion}', p['mode'] == 'find' and p['motion'] == motion
              and p['objects'][:1] in (['car'], ['vehicle'], ['truck']),
              f'{p["mode"]} {p["objects"]} {p["motion"]}')
    p = instruct.parse('find a car')
    check('find 不再被打发去 "HALO 原流程"', 'HALO' not in p['note'] and '动静都找' in p['note'])
    p = instruct.parse('find where 2 cars may collide')
    check('关系类指令仍是 dynamic (只看在动的)', p['mode'] == 'dynamic' and p['motion'] == 'moving')
    for key in ('text', 'mode', 'objects', 'predicate', 'motion', 'note'):
        check(f'返回里有 {key}', key in p)
    print()
    print('全部通过' if not FAILS else f'失败 {len(FAILS)} 项: ' + ', '.join(FAILS))
    sys.exit(len(FAILS))


if __name__ == '__main__':
    main()
