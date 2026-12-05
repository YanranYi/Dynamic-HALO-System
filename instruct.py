#!/usr/bin/env python3
"""
instruct -- one sentence in, [object words] + [predicate] out.

The professor's requirement is a single instruction like "find where 2 cars
may collide".  No image patch looks like a collision: the sentence names a
predicate over trajectories, so it must be split, not embedded whole.

  "find where 2 cars may collide"        -> objects [car],        predicate collide
  "watch for trucks near pedestrians"    -> objects [truck, pedestrian], near
  "find a car"                           -> find [car] in BOTH layers (parked + moving)
  "find a moving car" / "find parked cars" -> find, only that layer

No predicate is a FIND task, answered from both layers of the world model:
the static layer (things that stay) and the dynamic layer (tracked movers).
The sentence never picks a "static system" vs a "dynamic system" -- it only
says where to look; an optional motion word narrows it to one layer.

This is the rule-based version: a word list for objects, keyword sets for
predicates.  It is deliberately a thin, replaceable layer -- an LLM (Qwen /
DeepSeek API) can take its place later for free-form language; everything
downstream (AutoBG grounding, tracker, predicate evaluation) stays the same.

Usage:  python3 instruct.py "find where 2 cars may collide"
"""
import re
import sys

# surface form -> the bare query word handed to the grounding layer
OBJECTS = {
    'car': 'car', 'cars': 'car', 'vehicle': 'vehicle', 'vehicles': 'vehicle',
    'truck': 'truck', 'trucks': 'truck', 'bus': 'bus', 'buses': 'bus',
    'pedestrian': 'pedestrian', 'pedestrians': 'pedestrian',
    'person': 'person', 'people': 'person', 'bike': 'bicycle',
    'bikes': 'bicycle', 'bicycle': 'bicycle', 'bicycles': 'bicycle',
    'motorcycle': 'motorcycle', 'motorcycles': 'motorcycle', 'boat': 'boat',
    'boats': 'boat', 'animal': 'animal', 'animals': 'animal',
}
OBJECTS_ZH = {'汽车': 'car', '卡车': 'truck', '货车': 'truck', '公交': 'bus',
              '行人': 'pedestrian', '自行车': 'bicycle', '车': 'car', '人': 'person'}
PREDICATES = {
    'collide': (('collide', 'collides', 'colliding', 'collision', 'collisions',
                 'crash', 'crashes', 'crashing'),
                ('相撞', '碰撞', '撞上', '撞到', '撞在一起')),
    'near': (('near', 'nearby', 'close', 'meet', 'meets', 'gather'),
             ('接近', '靠近', '聚集', '相遇')),
    'follow': (('follow', 'follows', 'following', 'tailgate', 'tailgating',
                'chase', 'chasing'),
               ('跟随', '尾随', '追逐', '跟车')),
}
PRED_ZH_NAMES = {'collide': '相撞', 'near': '接近', 'follow': '跟随'}
# optional motion qualifier: which layer(s) a find task reads
MOTION = {
    'moving': (('moving', 'driving', 'running', 'travelling', 'traveling', 'motion'),
               ('行驶', '在开', '开着', '移动', '运动', '在动')),
    'static': (('parked', 'stopped', 'stationary', 'static', 'still', 'standing', 'idle'),
               ('停着', '停放', '静止', '停下', '不动')),
}
MOTION_ZH = {'any': '动静都找', 'moving': '只找在动的', 'static': '只找停着的'}
FIND_VERBS = ('find', 'locate', 'search', 'look', 'show', 'where', 'spot', 'detect')
SKIP = {'a', 'an', 'the', 'all', 'any', 'some', 'every', 'each', 'for', 'me', 'is',
        'are', 'of', 'red', 'white', 'black', 'blue', 'green', 'yellow', 'grey',
        'gray', 'big', 'small', 'large'}
NOT_NOUNS = {'somewhere', 'something', 'anything', 'where', 'what', 'place', 'places'}


def parse(text):
    """-> dict(text, mode, objects, predicate, motion, note).
    mode 'dynamic': a relation (predicate) between movers, read from the tracks.
    mode 'find':    no predicate; find objects[0] in the layers `motion` names
                    ('any' = both, 'moving' = tracks only, 'static' = static
                    layer only)."""
    low = text.lower()
    words = re.findall(r'[a-z]+', low)
    predicate = None
    for name, (en, zh) in PREDICATES.items():
        if any(w in en for w in words) or any(k in text for k in zh):
            predicate = name
            break
    motion = 'any'
    for name, (en, zh) in MOTION.items():
        if any(w in en for w in words) or any(k in text for k in zh):
            motion = name
            break
    objects, seen = [], set()
    for w in words:
        o = OBJECTS.get(w)
        if o and o not in seen:
            objects.append(o)
            seen.add(o)
    for k, o in OBJECTS_ZH.items():
        if k in text and o not in seen:
            objects.append(o)
            seen.add(o)
    if predicate is None:
        if not objects:          # an object outside the word list: the word after the verb
            motion_words = {w for en, _ in MOTION.values() for w in en}
            for i, w in enumerate(words):
                if w in FIND_VERBS:
                    rest = [x for x in words[i + 1:] if x not in SKIP and x not in motion_words]
                    if rest and rest[0] not in NOT_NOUNS:
                        objects.append(rest[0])
                    break
        if not objects:
            return dict(text=text, mode='find', objects=[], predicate=None, motion=motion,
                        note='查找任务, 但没认出要找什么 (规则解析的局限, 接入 LLM 后解决)')
        return dict(text=text, mode='find', objects=objects, predicate=None, motion=motion,
                    note=f'查找 {objects[0]}: {MOTION_ZH[motion]} '
                         f'(静态层 = 停着的东西, 动态层 = 在动的东西)')
    if not objects:
        return dict(text=text, mode='dynamic', objects=['car'], predicate=predicate,
                    motion='moving',
                    note=f'谓词 {predicate}, 但没认出对象词, 先按 car 处理 (接入 LLM 后可解析任意对象)')
    return dict(text=text, mode='dynamic', objects=objects, predicate=predicate,
                motion='moving',
                note=f'对象 {objects} + 谓词 {predicate} ({PRED_ZH_NAMES[predicate]})')


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    p = parse(' '.join(sys.argv[1:]))
    for k, v in p.items():
        print(f'  {k:10s} {v}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
