# deep.rs

Deep CFR (Brown et al. 2019, "Deep Counterfactual Regret Minimization"). It replaces CFR's table of regrets with networks trained on sampled hands.

```seq One iteration, for each player
participant t as Traversal
participant r as Regret network
participant m as Regret memory
participant s as Strategy memory
loop traversals
  t -> r: policy at each decision
  t -> m: regrets at the player's own decisions
  t -> s: policy at the opponent's decisions
end
m -> r: train a new network from scratch
```

At the player's own decisions the traversal tries **every** action. At chance and opponent decisions it samples **one**. This is external sampling.

The strategy network is not used during traversal. `strategy_model` trains it when called, on the strategy memory. It learns the average policy over all iterations, and that average is what converges to equilibrium, not the latest regret network.

## With a depth limit

```flow LR One traversal when depth is set
walk[walk\nself-play game] -> start[random own decision]
start ==> visit[visit\ntry every action, n decisions]
visit ==> leaf{own leaf value?}
leaf -> fn[call leaf] : yes
leaf -> play[one playout] : no
```

`walk` keeps one of the player's decisions, each with equal chance, without knowing the game's length in advance. One time in four the player moves at random during the walk, so that positions the current policy avoids are still seen.

> [!NOTE]
> This is an approximation of Deep CFR. Positions are visited more often when the player's own policy leads there, which full external sampling avoids, and a playout is a noisy value. On Kuhn it still gets close to equilibrium, and a test checks that.

## Details that matter

- **Weights:** each example is weighted by its iteration number, so early, poor play counts less.
- **Memory:** when full, it uses reservoir sampling, which keeps an even sample of everything seen.
- **Target scale:** regrets are divided by their root mean square before training. Regret matching ignores scale, so the policy is the same, but one learning rate then suits different stakes.
- **No positive regret:** the policy picks the highest score, as in the paper. Tabular `Cfr` plays uniformly instead.
- **Policy cache:** `policies` remembers each information set's policy until that player's network is retrained.

> [!INVARIANT]
> `policies` must be cleared whenever `model` is replaced. A stale entry would mix two networks in one traversal.
