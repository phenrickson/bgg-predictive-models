# Embedding model: notes for the end-of-year model review

Notes from a December 2026 look at the production game embedding (`embeddings-v2026` v6, registered from experiment `game-embeddings/v4`) and the 2-D map built from it. Nothing here has been changed yet; these are items to consider when the models are refit.

## The embedding depends on other models

The embedding isn't a standalone model. Its inputs include outputs of other models, so it should be refit after them, and a change to them changes it.

- **Complexity model.** `predicted_complexity` is an input feature. Training and scoring both `INNER JOIN` the latest complexity predictions ([data.py](../../../src/models/embeddings/data.py)), so a game with no complexity prediction gets no embedding at all.
- **Description (text) embeddings.** These can be included as inputs (`include_description_embeddings`), and the query then joins the latest description embedding per game. v4 has this switched off.

## Items to consider

### 1. Use actual complexity where it's valid

Today every game takes `predicted_complexity`, including games whose real average weight is well established. Consider using the actual average weight when it's valid (for example, rated by at least a minimum number of users), and using the complexity model's prediction only for the rest. This is a small change, but it would make the embedding depend less on the complexity model for well-known games.

### 2. Raise the minimum count for rare mechanics

The only minimum today is the pipeline's `MinCountSelector`, which drops a binary feature seen in fewer than 10 training games. The preprocessor's own `mechanic_min_freq` and `category_min_freq` are 0. In v4 that threshold dropped 7 of 382 features:

- **5 mechanics:** Auction: English, Auction: Dexterity, Auction: Compensation, Auction: Dutch Priority, Resource Queue.
- **2 categories:** Fan Expansion, Third-Party Expansion.

So 187 of 192 mechanics stay in, many of them on very few games.

### 3. Curate or collapse mechanics

Many mechanics are near-duplicates or variants of one idea; the auction family above is one example. Collapsing them into broader groups would give each feature enough games to matter.

### 4. Games forming islands because of theme families

On the map, some games form their own clusters only because they share a family describing their theme or licence, not how they play. Examples are TV/movie/radio tie-ins and Monopoly. Families are kept when they match `family_allow_patterns` (`^Players:`, `^Category`, `^Sports`, `^Traditional`, `^Card`, `^Collectible`) and appear at least `family_min_freq` = 10 times.

### 5. Curate families and categories toward how games play

Do an exhaustive pass over families and categories so that similarity reflects how games play, not what they're about. "This is a game about a TV show" shouldn't make two games similar. This review decides which families and categories are kept, merged or dropped.

### 6. Test row normalization of the tag blocks

`TwoSDScaler` scales only the continuous columns, by 2 SD. The tag columns stay raw 0/1, so a game's pull from each block grows with how many tags it has there: a game with 6 families and 2 mechanics is described mostly by its families. This is one reason theme families (item 4) can dominate.

`RowNormalizer` ([transformers.py](../../../src/features/transformers.py)) already handles this, and some collection models use it via `normalize_row_families`. It L2-normalizes the mechanic, category and family blocks separately for each game. Every non-empty block then has length 1, so tag counts stop mattering and the three blocks carry equal weight per game. The embedding pipeline (`create_embedding_preprocessor`) doesn't use it today.

Test adding it before `TwoSDScaler`, which is where its docstring places it. It did reasonably well in some collection models, but it's untested in the other models. If mechanics should count for more than families even after that, a per-block weight on top is the remaining knob.

### 7. Weight individual tags by our priors

Instead of only keeping or dropping tags, give each mechanic, category and family a weight based on how much we believe it says about how a game plays. 0 drops a tag (a TV/movie tie-in family), a low weight keeps a theme quietly (Fantasy, Science Fiction), 1 is the default, and above 1 marks tags that are strongly about play (Deduction, Dexterity). The curation in item 5 then becomes a reviewable weight table in the repo, with one line per tag and a reason. Tags nobody has reviewed stay at 1.

Example: Cooperative Game. It's on about 10% of catalog games and splits the catalog the way people actually choose games, but today it doesn't hold a game's neighbourhood. Only 5 of Spirit Island's 10 nearest neighbours are cooperative; the others get there through other shared tags. Hanabi's top 10 also includes Ticket to Ride: The Card Game and Scopa. Pandemic looks fine (10 of 10 cooperative), but only because 6 of the 10 are Pandemic versions (item 8). Raising Cooperative Game's weight, not all the way, would make cooperative games find each other.

Similarly, consider putting more emphasis on complexity and playing time.

If this is combined with item 6, apply the weights **after** `RowNormalizer`. Applied before it, the weights only shift the balance among a game's own tags: a game whose only category is a down-weighted theme gets normalized straight back to length 1, so the down-weighting disappears exactly where it matters.

Priors are easy to set and hard to judge by eye, so score each version of the table with the similarity eval (`2026-08-31-embedding-similarity-eval-design.md`).

### 8. Decide how to handle reimplementations and new editions when fitting

Reimplementations, new editions and spin-offs share almost all their features with the original, so they dominate each other's neighbour lists. Pandemic's 10 nearest neighbours include 6 Pandemic versions (Legacy seasons 0, 1 and 2, Hot Zone, Rising Tide, Fall of Rome, Iberia), and 3 of Hanabi's are Hanabi editions. The recommendations already work around this by filtering them out. In fitting, they also give one game's feature profile several copies' worth of weight in the PCA.

Options to consider:

- **Deduplicate the fit set:** keep one game per reimplementation group (for example the most rated) when fitting, then still embed every game.
- **Down-weight copies** in the fit instead of dropping them.
- **Leave the fit alone** and keep handling it downstream, as the recommendations do now.

Whatever is chosen, the similarity eval's reimplementation check (Stage B: partners should rank near each other) should still hold. Deduplicating the fit must not push versions of the same game apart.

## Using the embedding in downstream models

The users-rated, average-rating and geek-rating models are to be rebuilt from first principles. A recurring oddity motivates this section: a new game can be predicted to be hugely popular and highly rated when none of its neighbours are in any way special. That can be right, but it suggests information is being left on the table. A plain k-nearest-neighbours model on outcomes doesn't do well, and the direct models are better, so the idea is to use neighbours alongside the direct models, not instead of them. A real estate model works the same way: a house's value comes from its fundamentals and its market, and is then checked against comparables.

Ideas:

- **Neighbours as a prior.** A similarity-weighted summary of the neighbours' outcomes as the prior mean, and their spread as its uncertainty.
- **Adjusted comparables.** As appraisers do, adjust each neighbour's outcome for how it differs from the game, using the direct model: `y_j + f(game) − f(j)`. Averaged over neighbours, this is the direct prediction plus the neighbours' average residual, `f(game) + mean(y_j − f(j))`. The direct model stays in charge, and the neighbourhood adds only what the model systematically misses there.
- **First test whether there's information to gain.** On past test years, check whether a game's residual from the direct model correlates with its neighbours' average residual. If it does, the neighbourhood carries signal the model isn't using. If it doesn't, the direct model already captures it.
- **Show the gap.** Even if it's not used in the prediction, showing "predicted 8.1; similar games average 7.0" tells a user that the prediction rests on something other than what kind of game this is (designer, publisher, pre-release signal).

This also ties into item 8 (how reimplementations count as neighbours) and into understanding how outcomes have drifted over time.

## Context: the embedding isn't the whole recommendation

The recommendation engine doesn't use raw embedding similarity on its own. It also filters and adjusts on things like complexity and rating. That stays outside the embedding. The point here is that the embedding should be judged on how well it captures similarity of play, and things like complexity and rating are handled downstream.

## Also noted: the experiment folder mixes two PCA fits

The trainer fits PCA twice: once on train only, to evaluate, and again on train + tune for the final model ([trainer.py](../../../src/models/embeddings/trainer.py)).

- The saved `train/tune/test_embeddings.parquet`, and the experiment's own UMAP coordinates built from them, come from the **first** fit.
- `pipeline.pkl`, which is what gets registered, and `umap_2d_model.pkl` come from the **refit**.

Production is consistent, because it embeds and maps with the refit. But anyone analysing the experiment folder is comparing two spaces. One linear map between them brings matching games to a median cosine of 0.9995. The fix is to save and project the final model's embeddings.
