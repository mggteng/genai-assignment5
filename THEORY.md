# Assignment 5, Part 2: Reinforcement Learning Theory

## Question 1

Setup: vocabulary {I, like, pizza}, episodes of exactly 3 words, uniform random policy (each word has probability 1/3 at every step), γ = 1, reward +10 only for "I like pizza".

### 1.1 Possible states

At each step there are 3 choices, so there are 3^1 = 3 one-word states and 3^2 = 9 two-word states.

**1-word states (3):** [I], [like], [pizza]

**2-word states (9):**
[I, I], [I, like], [I, pizza],
[like, I], [like, like], [like, pizza],
[pizza, I], [pizza, like], [pizza, pizza]

### 1.2 Terminal states

Number of 3-word sentences = 3 × 3 × 3 = **27**.
Only "I like pizza" gives a reward, so **1** terminal state has a non-zero reward (the other 26 give 0).

### 1.3 Value functions

Because γ = 1 and the only reward comes at the end,

V(s) = E[R | s] = 10 × P(reach "I like pizza" from s) + 0 × P(not reach it)

Under the uniform policy each remaining word must be the correct one, each with probability 1/3.

**(a) s0 = [ ]**: need "I", then "like", then "pizza".
P = (1/3)(1/3)(1/3) = 1/27, so V([ ]) = 10/27 ≈ **0.370**

**(b) s1 = [I]**: need "like", then "pizza".
P = (1/3)(1/3) = 1/9, so V([I]) = 10/9 ≈ **1.111**

**(c) s2 = [I, like]**: need "pizza".
P = 1/3, so V([I, like]) = 10/3 ≈ **3.333**

**(d) s3 = [I, pizza]**: the prefix already differs from "I like pizza", so no completion gets a reward.
P = 0, so V([I, pizza]) = **0**

Check with the Bellman equation (γ = 1, no intermediate reward):
V([I]) = (1/3)[V([I, I]) + V([I, like]) + V([I, pizza])] = (1/3)(0 + 10/3 + 0) = 10/9 ✓
V([ ]) = (1/3)[V([I]) + V([like]) + V([pizza])] = (1/3)(10/9 + 0 + 0) = 10/27 ✓

## Question 2

### 2.1 Q-learning update rule

Q(s, a) ← Q(s, a) + α [ r + γ · max_{a'} Q(s', a') − Q(s, a) ]

where r + γ · max_{a'} Q(s', a') is the TD target and the bracketed term is the TD error.

### 2.2 Updated Q([I], like)

Values:
- s = [I], a = like, so s' = [I, like]
- r = 0, because [I, like] is not a complete sentence and the reward is only given at the end
- Q([I], like) = 1.0, α = 0.5, γ = 1
- max_{a'} Q([I, like], a') = max(1.0, 0.5, 2.0) = 2.0 (action "pizza")

TD target = r + γ · max_{a'} Q(s', a') = 0 + 1 × 2.0 = 2.0
TD error = 2.0 − 1.0 = 1.0
Q([I], like) ← 1.0 + 0.5 × 1.0 = **1.5**

The value of choosing "like" after "I" goes up, because the best next action from [I, like] ("pizza") leads toward the rewarded sentence.
