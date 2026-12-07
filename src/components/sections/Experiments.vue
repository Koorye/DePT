<script setup>
import experiment from '../mds/experiment.mdx'
import experiment2 from '../mds/experiment2.mdx'
import SectionHead from '../SectionHead.vue'
const base = import.meta.env.BASE_URL
</script>

<template>
  <section id="experiments" class="sec">
    <SectionHead
      index="05"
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
        <span class="fig__label">Fig. 04</span>
        <div class="fig__text"><experiment /></div>
      </figcaption>
    </figure>

    <figure class="fig exp-wide">
      <div class="fig__frame">
        <img :src="base + 'exp2.png'" alt="Per-dataset base, new and harmonic-mean accuracy for six prompt-tuning baselines with and without DePT across 11 datasets"
          width="1001" height="825" loading="lazy" decoding="async" />
      </div>
      <figcaption class="fig__cap">
        <span class="fig__label">Fig. 05</span>
        <div class="fig__text"><experiment2 /></div>
      </figcaption>
    </figure>
  </section>
</template>

<style scoped>
.exp-lead {
  display: grid;
  grid-template-columns: minmax(0, 0.85fr) minmax(0, 1.15fr);
  gap: clamp(1.6rem, 4vw, 3rem);
  align-items: center;
  margin-top: 1rem;
}

.exp-lead .fig__frame {
  max-width: 430px;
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
