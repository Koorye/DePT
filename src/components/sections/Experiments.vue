<script setup>
import experiment from '../mds/experiment.mdx'
import experiment2 from '../mds/experiment2.mdx'
import SectionHead from '../SectionHead.vue'
const base = import.meta.env.BASE_URL
</script>

<template>
  <section id="experiments" class="sec">
    <SectionHead
      index="04"
      kicker="Experiments"
      title="Consistent gains across six baselines"
      lede="Eleven datasets, six prompt-tuning methods, and no base–new tradeoff."
    />

    <figure class="fig exp-lead">
      <div class="fig__frame">
        <img :src="base + 'exp1.png'" alt="Base versus new accuracy for six prompt-tuning baselines with and without DePT"
          width="454" height="434" loading="lazy" decoding="async" />
      </div>
      <figcaption class="fig__cap">
        <span class="fig__label">Fig. 03</span>
        <div class="fig__text">
          <experiment />
          <p class="exp-lead__read">
            <strong>Reading the plot.</strong> Each arrow starts at a baseline and ends at
            +DePT. A better adapter should move up on new-task accuracy and right on base-task
            accuracy at the same time.
          </p>
          <p class="exp-lead__read">
            <strong>No base–new tradeoff.</strong> All six baselines improve on both axes. CoOp
            moves from 81.50 / 69.77 to 83.66 / 71.82, and PromptSRC reaches the best harmonic
            mean at 80.43.
          </p>
          <p class="exp-lead__read">
            <strong>Why it matters.</strong> The gain is not one lucky benchmark: it holds across
            11 datasets, 4 / 8 / 16 shots, cross-dataset transfer and domain shift, while adding
            only a small head to the prompt-tuning pipeline.
          </p>
          <div class="exp-lead__stats">
            <div>
              <b>+2.05</b>
              <span>new accuracy · CoOp</span>
            </div>
            <div>
              <b>+2.11</b>
              <span>harmonic mean · CoOp</span>
            </div>
            <div>
              <b>6 / 6</b>
              <span>baselines improve</span>
            </div>
          </div>
          <p class="exp-lead__note">H is the harmonic mean of base- and new-task accuracy.</p>
        </div>
      </figcaption>
    </figure>

    <figure class="fig exp-wide">
      <div class="fig__frame">
        <img :src="base + 'exp2.png'" alt="Per-dataset base, new and harmonic-mean accuracy for six prompt-tuning baselines with and without DePT across 11 datasets"
          width="1001" height="825" loading="lazy" decoding="async" />
      </div>
      <figcaption class="fig__cap">
        <span class="fig__label">Fig. 04</span>
        <div class="fig__text"><experiment2 /></div>
      </figcaption>
    </figure>
  </section>
</template>

<style scoped>
.exp-lead {
  display: grid;
  grid-template-columns: minmax(0, 0.8fr) minmax(0, 1.2fr);
  gap: clamp(1.6rem, 4vw, 3rem);
  align-items: start;
  margin-top: 1rem;
}

.exp-lead .fig__frame {
  max-width: 400px;
}

.exp-lead .fig__cap {
  display: flex;
  flex-direction: column;
  gap: 0.6rem;
  margin-top: 0;
}

.exp-lead .fig__text {
  font-size: var(--fs-small);
  line-height: 1.65;
}

.exp-lead__read {
  margin: 0.8rem 0 0;
  color: var(--ink-soft);
  font-size: 0.88rem;
  line-height: 1.65;
}

.exp-lead__read strong {
  color: var(--ink);
  font-weight: 600;
}

.exp-lead__stats {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.8rem;
  margin-top: 1.1rem;
  padding-top: 0.75rem;
  border-top: 1px solid var(--line);
}

.exp-lead__stats b {
  display: block;
  color: var(--ink);
  font-family: var(--ff-display);
  font-size: 1.05rem;
  font-variant-numeric: tabular-nums;
  font-weight: 500;
  letter-spacing: -0.02em;
  line-height: 1.25;
}

.exp-lead__stats span {
  display: block;
  margin-top: 0.12rem;
  color: var(--ink-mute);
  font-family: var(--ff-mono);
  font-size: 0.58rem;
  letter-spacing: 0.03em;
  line-height: 1.4;
  text-transform: uppercase;
}

.exp-lead__note {
  margin: 0.45rem 0 0;
  color: var(--ink-mute);
  font-size: 0.72rem;
  line-height: 1.5;
}

.exp-wide {
  margin-top: clamp(2rem, 4vw, 3rem);
}

@media (max-width: 900px) {
  .exp-lead {
    grid-template-columns: minmax(0, 1fr);
    gap: 1.2rem;
  }

  .exp-lead .fig__frame {
    max-width: 100%;
  }
}
</style>
