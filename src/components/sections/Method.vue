<script setup>
import method from '../mds/method.mdx'
import SectionHead from '../SectionHead.vue'
const base = import.meta.env.BASE_URL
</script>

<template>
  <section id="method" class="sec">
    <SectionHead
      index="04"
      kicker="Method"
      title="Decouple the base, preserve the shared"
      lede="A channel-adjusted head isolates base-specific knowledge while the ITM head keeps task-shared features intact."
    />

    <figure class="fig">
      <div class="fig__frame">
        <img :src="base + 'method.png'" alt="Overview of DePT: prompt tuning with the ITM and CAT heads, base-task test-time fusion, and zero-shot inference on new tasks"
          width="1543" height="529" loading="lazy" decoding="async" />
      </div>
      <figcaption class="fig__cap">
        <span class="fig__label">Fig. 03</span>
        <span class="fig__text">
          During prompt tuning on the base task, the ITM head keeps task-shared knowledge while
          the CAT head decouples base-specific knowledge into an isolated feature space. On the
          base task, test-time knowledge fusion combines both heads; on new tasks, the ITM head
          alone supports zero-shot generalization.
        </span>
      </figcaption>
    </figure>

    <div class="prose method__prose">
      <method />
    </div>
  </section>
</template>

<style scoped>
.method__prose {
  margin-top: 1.8rem;
}
</style>
