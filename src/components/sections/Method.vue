<script setup>
import method from '../mds/method.mdx'
import SectionHead from '../SectionHead.vue'
const base = import.meta.env.BASE_URL
</script>

<template>
  <section id="method" class="sec">
    <SectionHead
      index="03"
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
        <span class="fig__label">Fig. 02</span>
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

    <ol class="method-steps">
      <li>
        <span class="method-steps__n">01</span>
        <b>Decouple</b>
        A channel-wise transform <span class="formula">f′ = γ ⊙ f + β</span> followed by a linear
        classifier forms the CAT head, moving base-specific knowledge into an isolated feature
        space.
      </li>
      <li>
        <span class="method-steps__n">02</span>
        <b>Preserve</b>
        The standard ITM head remains in the original common space, keeping the image–text
        alignment that supports zero-shot generalization to new classes.
      </li>
      <li>
        <span class="method-steps__n">03</span>
        <b>Fuse</b>
        Train with <span class="formula">L = λL<sub>CAT</sub> + (1−λ)L<sub>ITM</sub></span>.
        On the base task, fuse the two predictions,
        <span class="formula">p = λp<sub>CAT</sub> + (1−λ)p<sub>ITM</sub></span>; new tasks use
        the ITM head alone.
      </li>
    </ol>

    <p class="method__note">
      λ = 0.7 works best across the 11 datasets. Keeping the ITM head is essential: with
      λ = 1.0, new-task accuracy drops sharply. The extra cost is only
      <span class="formula">(2 + N/2)K</span> parameters and about 2 MB of memory.
    </p>
  </section>
</template>

<style scoped>

.method__prose {
  margin-top: 1.6rem;
}

.method-steps {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: clamp(1.2rem, 2.4vw, 2rem);
  margin: 2.2rem 0 0;
  padding: 0;
  list-style: none;
}

.method-steps li {
  padding-top: 0.7rem;
  border-top: 1px solid var(--line-strong);
  color: var(--ink-soft);
  font-size: 0.9rem;
  line-height: 1.6;
}

.method-steps__n {
  display: block;
  margin-bottom: 0.35rem;
  color: var(--accent);
  font-family: var(--ff-mono);
  font-size: 0.68rem;
  letter-spacing: 0.08em;
}

.method-steps b {
  display: block;
  margin-bottom: 0.2rem;
  color: var(--ink);
  font-size: 0.95rem;
  font-weight: 600;
}

.formula {
  color: var(--ink);
  font-family: var(--ff-mono);
  font-size: 0.85em;
  white-space: nowrap;
}

.method__note {
  margin: 1.35rem 0 0;
  padding-top: 0.9rem;
  border-top: 1px solid var(--line);
  color: var(--ink-mute);
  font-size: 0.82rem;
  line-height: 1.6;
}

@media (max-width: 760px) {
  .method-steps {
    grid-template-columns: minmax(0, 1fr);
    gap: 1rem;
  }
}
</style>
