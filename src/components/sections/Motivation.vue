<script setup>
import motivation from '../mds/motivation.mdx'
import SectionHead from '../SectionHead.vue'
const base = import.meta.env.BASE_URL
</script>

<template>
  <section id="motivation" class="sec">
    <SectionHead
      index="02"
      kicker="Motivation"
      title="Why prompt tuning hits a tradeoff"
      lede="Base-specific knowledge floods the feature channels, and new-task accuracy pays for it."
    />

    <figure class="fig">
      <div class="fig__frame">
        <img :src="base + 'motivation.png'" alt="Channel importance across feature channels for base and new tasks on FGVC-Aircraft and EuroSAT"
          width="1113" height="264" loading="lazy" decoding="async" />
      </div>
      <figcaption class="fig__cap">
        <span class="fig__label">Fig. 01</span>
        <span class="fig__text">
          Channel Importance (CI) scores for base and new tasks on FGVC-Aircraft (a–b) and
          EuroSAT (c–d). Prompt tuning shifts channel importance toward base-specific knowledge;
          DePT moves the CI-Base : CI-New ratio back toward the Oracle.
        </span>
      </figcaption>
    </figure>

    <div class="prose motivation__prose">
      <motivation />
    </div>
  </section>
</template>

<style scoped>
.motivation__prose {
  margin-top: 1.8rem;
}
</style>
