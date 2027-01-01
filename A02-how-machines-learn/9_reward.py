import numpy as np
rng = np.random.default_rng(1)
wall = {(1,1), (1,2), (1,3), (3,2), (3,3), (3,4), (4,4)}
prize = {(3, 0): 1, (5, 5): 10}          # a small one nearby, a big one far away
moves = [(0,1), (1,0), (0,-1), (-1,0)]
value = np.zeros((6, 6, 4))              # how good is each move in each place?

for attempt in range(1, 1001):
    place, steps = (0, 0), 0
    curious = max(0.05, 1 - attempt / 700)
    while place not in prize:
        best = np.flatnonzero(value[place] == value[place].max())
        m = rng.integers(4) if rng.random() < curious else rng.choice(best)
        nxt = (place[0] + moves[m][0], place[1] + moves[m][1])
        if min(nxt) < 0 or max(nxt) > 5 or nxt in wall: nxt = place
        got = prize[nxt] if nxt in prize else 0.95 * value[nxt].max()
        value[place][m] += 0.5 * (got - value[place][m])
        place, steps = nxt, steps + 1
    if attempt in (1, 2, 3, 100, 300, 500, 700, 1000):
        print("attempt", attempt, "prize", prize[place], "steps", steps)
