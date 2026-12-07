<script setup>
defineProps({
  roleText: { type: String, default: 'the first author' },
})
</script>

<template>
  <section class="credits" aria-label="Author contributions">
    <div class="credits__inner">
      <p class="credits__label">Author contributions</p>
      <div class="credits__body">
        <p>
          Project page by
          <a href="https://koorye.github.io/home/" target="_blank" rel="noopener noreferrer">Shihan Wu</a>,
          {{ roleText }} of this work. He led the motivation, method, experiments, and all figures.
          Official author order follows the published paper.
        </p>
        <a
          class="credits__link"
          href="https://koorye.github.io/home/#publications"
          target="_blank"
          rel="noopener noreferrer"
        >
          More about Shihan <span aria-hidden="true">↗</span>
        </a>
      </div>
    </div>
  </section>
</template>

<style scoped>
.credits {
  margin-top: 0;
  padding: 1.6rem 0 2.8rem;
  border-top: 1px solid var(--line);
}

.credits__inner {
  display: grid;
  grid-template-columns: 180px minmax(0, 1fr);
  align-items: baseline;
  gap: 0.9rem;
}

.credits__label {
  margin: 0;
  color: var(--accent);
  font-size: 0.6875rem;
  font-weight: 500;
  letter-spacing: 0.1em;
  line-height: 1.6;
  text-transform: uppercase;
}

.credits__body p {
  margin: 0;
  color: var(--ink-soft);
  font-size: 0.86rem;
  line-height: 1.65;
}

.credits__body a {
  color: var(--ink-soft);
  text-decoration: underline;
  text-underline-offset: 2px;
}

.credits__body a:hover {
  color: var(--accent);
}

.credits__link {
  display: inline-block;
  margin-top: 0.35rem;
  color: var(--accent) !important;
  font-size: 0.78rem;
  text-decoration: none !important;
}

.credits__link:hover {
  text-decoration: underline !important;
}

@media (max-width: 640px) {
  .credits {
    padding: 1.3rem 0 2.2rem;
  }

  .credits__inner {
    grid-template-columns: minmax(0, 1fr);
    align-items: start;
    gap: 0.35rem;
  }
}
</style>
