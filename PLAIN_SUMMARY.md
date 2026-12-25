# What we did and what we found, in plain language

*Last updated 25 Dec 2026, 00:23 IST. The full technical report with every number is REPORT.md.*

## The question

A "world model" is a neural network that learns how an environment behaves, so it can imagine what it will see next. A common weakness is long stretches of imagination. If you show the model the first part of a walk and then ask it to imagine the next 100 steps, it slowly drifts and forgets what places looked like.

Our idea: let the model **look things up in its own memory**. Before predicting the next view, it picks a handful (8) of specific moments from its past and uses them. For example: "I was in this corridor 150 steps ago; what did it look like then?" The question is whether learning *which* past moments to look up helps the model stay accurate over long imagined walks.

## The test world

A small grid maze, 19 by 19 squares. An agent walks around and sees only a 7 by 7 patch in front of it.
- The model watches the first 200 steps of the walk for real.
- Then it has to imagine the next 100 steps, given only the actions taken.
- Some of the squares it must predict were seen earlier in the walk, but not in the last 16 steps. We call these "memory" squares: getting them right requires actually remembering.

We compared seven versions of the model, three training runs each:
- **A**: no memory at all, only the last 16 steps.
- **B**: our idea. It *learns* which 8 past moments to look up.
- **C**: looks at the entire history at once (more expensive).
- **D**: a "cheating" version that is told the best 8 past moments. It shows the best case.
- **E**: picks 8 past moments at random.
- **F**: picks the past moments that look most similar to the current one.
- **G**: a classic recurrent network that carries a compressed summary forward.

We also ran a "control" world where remembered squares are secretly changed after you leave, so memory is useless there. This checks that any gain really comes from memory and not from something else.

## Main findings

**1. Learned lookup works, and works as well as the cheating version.** On memory squares during 100 imagined steps:
- The no-memory model A drops to about 18% correct, worse than simple guessing. It loses track of the maze.
- The learned-lookup model B gets about 61%, the same as the cheating oracle D (61%).
- So B closes the whole gap between "no memory" and "perfect lookup".

**2. It doesn't beat simply looking at everything.** The full-history model C also gets about 61%. At this history length (300 steps), looking at everything is cheap and equally good. Learned lookup has to prove itself where looking at everything is too expensive. That is the "long history" experiment running now.

**3. Which moments you pick matters.**
- Random picks (E) get about 40%.
- "Most similar" picks (F) get only about 25%. F mostly picks its own imagined frames, which drift.
- Even when F is forced to pick only real past frames, it reaches about 40%, no better than random.
- The learned picks (B) add about 20 points over random.

**4. In the control world, memory gives no benefit**, as it should. B doesn't magically do better when memory is useless; it is slightly worse on never-seen squares.

**5. Two alternative model designs ("JEPA-style" and "a predictor with a diffusion head") show the same direction, but weaker.** These models predict an abstract summary of the next view instead of the view itself. In them, learned lookup closes about 80% of the gap to the cheating version, not 100%. Their scores are read out differently, so they can't be compared directly with the main version's, and these runs were also undertrained.

## Things that make us cautious

- **Not fully trained.** Every run was still improving when it stopped. The gaps between versions could change with longer training.
- **Two "languages" inside the model.** After the main study we found an internal mismatch. When the model imagines a frame, its internal code for that frame is quite different from the code it would give the real frame: about as different as two unrelated frames. So during imagination its memory mixes two kinds of code.
  - All versions share this, so the comparison is still fair.
  - But two results might be partly caused by it: the no-memory model collapsing so badly, and part of B's advantage on never-seen squares.
  - We have proposed a rerun that fixes the mismatch to check which conclusions survive.
- **The model is given its position.** Every version knows where it is in the maze. That may make lookup easy ("what did I see at this spot?"). So we are testing lookup without position (below).
- **Three training runs per version** and one maze type. Small differences (under about 1 point) shouldn't be read into.

## Follow-ups in progress

- **Lookup without position ("B-content"): done, all three training runs.**
  - Without position, the learned lookup is slightly *worse* than random picks: about 36% against random's 40%, worse in every run.
  - It still beats no memory at all (36% against 18%), but only because having any real past frames helps. Random picks of real past frames give 42%.
  - Its preferences are almost flat. It barely prefers any past moment over another, and the 8 moments it picks together show less of what the target needs than 8 random picks would (41% against 55%).
  - So in this setup, B's success depends on knowing its position.
  - **Why it fails:** when a separate small "picker" is trained directly to find the right moments from the same internal codes, about 60% of its picks are useful, against about 18% for random. This held on both runs checked so far. The information is there; the model just never learns to use it from its normal training signal.
- **Teaching the picker directly, inside the model ("supervised" check): done, all three training runs.**
  - When the picker is told which past moments show the target, it finds them: about two thirds of its picks are useful (random: under one fifth), and together its 8 picks show 85% of what the target needs (random: 55%).
  - On one-step predictions this beats random real frames in every run, by about 2 points.
  - On long imagined walks it helps less: 46% against random real frames' 42%, but it varies a lot between runs (+3, +8 and +1 points). During imagination the model looks things up using its own imagined frames, and its picks get worse (coverage falls from 85% to 65%). With position, picks stay right (98%).
  - So even a picker that is taught the answer closes only about a fifth of the gap to perfect lookup. Much of what's left seems to come from looking things up with imagined frames rather than real ones.
- **Fix 1, "soft then hard": done, all three training runs. It works, partly.** Early in training the model looks softly at all past moments, then narrows to 8 by the middle of training.
  - On long imagined walks: 47% against random real frames' 42%, better in every run (+6, +7 and +3 points), more than the run-to-run variation. By our agreed test, this fix helps.
  - It even matches the supervised check (47% against 46%), without being told the answer. Its picks hold up better during imagination.
  - It closes about a quarter of the gap to perfect lookup. Lookup with position (61%) is still far ahead.
- **Fix 2, learning from how much each moment helps: done, all three runs. It does not work.**
  - During training the picker does learn which past moments help: the 8 it picks become several times more useful than 8 random ones.
  - But on long imagined walks it scores 37%, below random real frames (42%) in every run. While imagining, it starts picking the model's own imagined frames instead of real ones (in one run half its picks), and those carry little real information.
  - Its preferences end up almost perfectly flat, so small changes during imagination flip what it picks.
  - Even when it is only allowed to pick real frames, it stays at random's level (41% against 42%) and well below fix 1 (48%).
- **Fixing the "two languages" problem: test done, rerun running.** We added a training term that pulls the model's imagined code towards the code of the real frame, and tried four strengths on one run.
  - The weakest non-zero strength (0.1) was the only one that didn't make the pictures worse, so it was chosen by the agreed rule.
  - With it, during long imagined walks, the imagined codes are far closer to the real ones (similarity 0.53 against 0.08 before), and a frame read from its real code is now right 88% of the time (70% before).
  - One side effect: codes of different frames are somewhat more alike than before, but well within our checks.
  - All agreed conditions were met, so the rerun of all main versions (no memory, learned lookup, the "soft then hard" fix, lookup without position, perfect lookup; 3 runs each) started automatically at 16:08 IST. It should finish around 1:00 IST on 26 Dec, unless Memory Maze needs the GPU first.
- **Long history.** A bigger maze (41 by 41) with a 1,000-step real walk before imagining. This is where looking at everything gets expensive and selective lookup could pay off. Moved to after Memory Maze (about 12 hours).
- **Memory Maze**, a standard published benchmark (3D mazes seen from the agent's eyes, 1,000-step walks), so our results can be compared with other people's. We have:
  - downloaded the data and checked it;
  - built and tested a tool that works out which maze tiles the agent can actually see at each moment;
  - agreed on the design;
  - set up the order of work: speed test, then the frame checker, then a short test of the "stay close to the real thing" setting, then the main runs. The small-maze rerun waits until Memory Maze no longer needs the GPU.

  Results will be shown separately for test mazes whose layout also appears in training (299 walks) and mazes never seen in training (701 walks). As in the small maze, the versions that look things up without knowing position are also tested with lookup limited to real moments only. The bar they have to beat is random lookup limited the same way.

  Training waits until the GPU is free. Note: Google Drive temporarily blocks further downloads after heavy use. We have 11,600 of the 29,000 training walks so far, and the rest download automatically as Google allows.

## In one sentence

Letting a world model look up the right moments from its past keeps its long imagined walks accurate, as well as perfect lookup does, in a small maze. Without knowing its position, it currently picks no better than random. Whether that can be fixed, whether lookup beats simply looking at everything, and whether it holds on a standard benchmark is what we are testing now.
