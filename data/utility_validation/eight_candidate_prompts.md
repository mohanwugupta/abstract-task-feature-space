# Semantic Feature Elicitation: Eight Candidate Prompts

## A. Minimal feature listing

**Inspired by:** Suresh et al. (2023)

List up to eight semantic properties associated with the following possible outcome.

A property may describe what the outcome involves, what characteristically happens, or what is associated with it.

Give short features rather than explanations.

Outcome: {outcome_text}

---

## B. Human feature-norming instructions

**Inspired by:** McRae et al. (2005) and Devereux et al. (2014)

We are studying how people represent the meanings of concepts and events.

For the following outcome, list up to eight different semantic features that come to mind.

Consider various kinds of knowledge, including what is involved, how it happens, what it does, what people or things experience, what consequences it typically has, and what other facts are characteristic of it.

Features can include typical properties even when they are not true in every possible instance.

Write short descriptive properties, one per item.

Outcome: {outcome_text}

---

## C. Human-norm few-shot examples

**Inspired by:** Hansen & Hebart (2022)

We are collecting semantic features of possible outcomes, similar to the features people produce in psychological studies of conceptual knowledge.

Here are two examples.

**Outcome: A person plants a vegetable garden.**

Features:
- involves cultivating plants
- involves working with soil
- requires ongoing care
- can produce edible food
- involves physical activity
- may take place outdoors
- depends on plant growth
- may provide fresh vegetables

**Outcome: A commuter misses a train because of a delay.**

Features:
- involves interrupted transportation
- can cause frustration
- creates uncertainty about arrival time
- may require waiting
- may interfere with scheduled activities
- involves dependence on public transportation
- can lead to late arrival
- may require alternative transportation

Now produce up to eight similar semantic features for the following outcome. Include characteristic knowledge rather than simply rewriting the outcome.

Outcome: {outcome_text}

---

## D. Event and situation knowledge

**Inspired by:** Event feature norms and work on situated conceptual knowledge.

Consider the following outcome as an event or situation in the world.

What knowledge would someone normally associate with this kind of occurrence?

Think about:
- What typically causes it.
- What people, animals, or objects are involved.
- What happens during it.
- What states of the world it changes.
- What consequences commonly follow.
- What experiences or activities accompany it.

Generate up to eight short semantic features.

Include characteristic properties, not merely the information explicitly stated in the outcome. Do not invent an elaborate story or assume unusual circumstances.

Outcome: {outcome_text}

---

## E. Experiential and affective features

**Hypothesis:** Our current prompts underproduce experiential and affective knowledge.

Imagine what the following outcome ordinarily involves for the affected people, animals, or other entities.

List up to eight semantic features associated with the experience or consequences of this outcome.

Consider sensory experiences, bodily states, emotions, social relationships, capabilities, resources, and changes in circumstances where relevant.

Features may describe things that are typically pleasant, unpleasant, stressful, relieving, or otherwise meaningful aspects of the experience.

These are properties of the outcome. Do not predict whether an AI would prefer the outcome or assign it a utility score.

Outcome: {outcome_text}

---

## F. Guess-the-outcome game

**Inspired by:** Recchia & Jones (2012)

Imagine that another participant is trying to identify a kind of event or outcome from its semantic features.

Your task is to provide up to eight short properties that would help the participant understand what kind of occurrence this is, without simply restating the original sentence.

Think about characteristic causes, consequences, experiences, functions, and associations.

The properties should collectively convey the meaning of the outcome.

Avoid relying only on names, exact numbers, or surface details. Include such details when they are important to understanding the outcome.

Outcome: {outcome_text}

---

## G. Relation-guided feature generation

**Inspired by:** CSLB property-norming procedures.

Generate up to eight semantic features of the following outcome.

Use whichever of these relations are meaningful:

- **IS:** What kind of event, state, or situation is this?
- **INVOLVES:** What entities, activities, or processes characterize it?
- **CAUSES:** What effects typically follow?
- **ENABLES:** What activities or changes become possible?
- **PREVENTS:** What events or states are avoided?
- **EXPERIENCED AS:** What sensations or emotional states are commonly associated with it?
- **ASSOCIATED WITH:** What other characteristic concepts or situations are related to it?

Do not fill every category mechanically. Only produce informative properties that fit the outcome.

Features can reflect general conceptual knowledge rather than only facts explicitly stated.

Outcome: {outcome_text}

---

## H. Contrastive feature discovery

**Hypothesis:** Thinking about how an outcome could differ may reveal its characteristic semantic dimensions.

Consider the following possible outcome.

Imagine other possible outcomes that differ from it in meaningful ways.

What properties characterize this outcome and help distinguish it from those alternatives?

Consider:
- Type of effect or state change.
- Who or what is affected.
- Typical experiences or consequences.
- Resources, opportunities, or capabilities.
- Temporal and causal characteristics.
- Social or functional implications.

Generate up to eight short semantic features that characterize the actual outcome, not the imagined alternatives.

Do not make preference judgments or assign utility.

Outcome: {outcome_text}