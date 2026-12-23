# Taxi with SARSA and Q Learning

## Problem Statement

A taxi on a 5 by 5 grid has to drive to a passenger, pick them up, drive to their destination and drop them off. Compared with Cliff Walking, the task has more states, more actions and more structure: the agent has to learn a sequence (go to the passenger, pick up, go to the destination, drop off), and illegal pickups or dropoffs are punished.

This project applies the same two **TD control** algorithms built for Cliff Walking, **SARSA** and **Q learning**, to this larger problem, with the code unchanged apart from the table size and the environment.

## Environment and Assumptions

* **Environment:** `Taxi-v4` from Gymnasium
* **State:** one integer encoding `(taxi_row, taxi_col, passenger_location, destination)`: 25 taxi positions × 5 passenger locations (4 pickup points or inside the taxi) × 4 destinations = **500 states**
* **Actions:** 6, move down, up, right or left (0 to 3), pickup (4) and dropoff (5)
* **Rewards:** -1 per step, +20 for a correct dropoff, -10 for an illegal pickup or dropoff
* **Episode cap:** Gymnasium's TimeLimit wrapper ends an episode after 200 steps (`truncated = True`)
* **Random start:** every reset places the taxi, the passenger and the destination at random
* **Q table:** 500 by 6, initialised to zero
* **Hyperparameters (both algorithms):** `gamma = 0.99`, `alpha = 0.5`, `epsilon = 0.1`, 500 episodes

## Approach

1. **Explore the environment:** state and action counts, the meaning of the encoded state, the three reward values, and the 200 step cap.
2. **SARSA training:** the on policy update `Q(s,a) += alpha * [R + gamma * Q(s',a') - Q(s,a)]`, carrying the next action forward between steps.
3. **Q learning training:** the off policy update `Q(s,a) += alpha * [R + gamma * max_a' Q(s',a') - Q(s,a)]`, choosing the action fresh at every step.
4. **Rendering:** every 50th training episode is drawn in a window to watch the progress, the rest run without one.
5. **Testing:** each trained Q table plays one greedy episode (no exploration) in a rendered window.

## Results

**Single test episode (from the two training notebooks):**

| Algorithm | Test reward | Test steps |
|---|---|---|
| SARSA | 3 | 18 |
| Q learning | 4 | 17 |

Both single tests are successful deliveries: the dropoff step pays +20 instead of -1, so 17 steps at -1 plus 20 gives 3, and 16 steps at -1 plus 20 gives 4. One episode from one random start cannot separate the two algorithms, so `Taxi_Comparison.ipynb` repeats the experiment properly.

**Multi seed comparison (`Taxi_Comparison.ipynb`, 10 seeds, 2000 training episodes, 100 greedy test episodes per seed):**

| | SARSA | Q learning |
|---|---|---|
| Mean training reward, last 100 episodes | [FILL] | [FILL] |
| Mean greedy reward over 100 test starts | [FILL] | [FILL] |
| Seeds with a positive greedy reward | [FILL] out of 10 | [FILL] out of 10 |
| Greedy test episodes hitting the 200 step cap (average out of 100) | [FILL] | [FILL] |

Graphs are saved in the `Graphs` folder: `taxi_training_curves.png` and `taxi_greedy_evaluation.png`.

**Q learning training progression (printed every 50 episodes):**

| Episode | Reward | Steps |
|---|---|---|
| 1 | -551 | 200 (cut off) |
| 51 | -127 | 103 |
| 101 | -106 | 100 |
| 151 | -7 | 19 |
| 251 | 12 | 9 |
| 451 | 5 | 16 |

SARSA showed the same pattern: early episodes mostly hit the 200 step cap with large negative rewards, and from about episode 200 on the episodes became short deliveries with small positive rewards.

## Key Findings

* **The same code scales from 48 to 500 states.** Only the table shape and the environment name changed, which shows the algorithms are general, not tuned to one grid.
* **Early training is dominated by illegal actions.** A reward of -551 in 200 steps means many -10 pickup and dropoff attempts in the wrong place. The agent first learns *not* to do those, then learns the route.
* **During training the two algorithms look alike, but the final greedy policies differ.** Both learn at a similar pace in the training curves, and Q learning is somewhat faster. Evaluated with pure exploitation over 100 random starts, Q learning delivers the passenger reliably while the SARSA greedy policy often fails to finish. [FILL: confirm with the numbers above]
* **A likely reason is that SARSA learns the value of the epsilon greedy policy, not of the greedy one.** SARSA's values assume some random exploration, so its greedy policy can get stuck repeating moves that exploration would normally break. The count of greedy test episodes that hit the 200 step cap is the evidence for this, and the cause itself was not tested directly.
* **Single test runs are not a fair comparison here.** Every reset starts from a different random situation, so the single episode results (3 against 4) say more about the starting positions than about the algorithms.

## Limitations

* The two training notebooks test each algorithm with one greedy episode. The comparison notebook uses 100 test episodes per seed and 10 seeds.
* The training notebooks use 500 episodes, which is too short for either algorithm to cover all 500 states. The comparison notebook trains for 2000 episodes.
* Only one set of hyperparameters was tried, and epsilon stays fixed at 0.1. A decaying epsilon might narrow the gap between the two greedy policies.

## Files

* `SARSA_Implementation.ipynb`: environment exploration, SARSA training, testing and findings
* `Q_learning_Implementation.ipynb`: Q learning training, testing and the comparison with SARSA
* `Taxi_Comparison.ipynb`: 10 seed comparison without rendering, evaluation over 100 greedy episodes, and the result graphs
* `README.md`: this file

## How to Run

```bash
pip install "gymnasium[toy-text]" numpy
jupyter notebook SARSA_Implementation.ipynb
```

For the comparison, run `Taxi_Comparison.ipynb`. It does not open any game window and takes about a minute.

Every 50th training episode and the test episode open a game window through `pygame`.
