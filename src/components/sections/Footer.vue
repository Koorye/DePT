<template>
  <footer class="footer">
    <div class="footer__inner shell">
      <p class="footer__copy">© 2024 Ji Zhang · DePT: Decoupled Prompt Tuning</p>
      <nav class="footer__links" aria-label="Footer">
        <a href="https://koorye.github.io/home/">Homepage</a>
        <a href="https://github.com/Koorye/DePT" target="_blank" rel="noopener noreferrer">GitHub</a>
        <a href="https://arxiv.org/abs/2309.07439" target="_blank" rel="noopener noreferrer">arXiv</a>
        <a href="#top">Back to top</a>
      </nav>
      <p class="footer__credit">
        Project page and figures by
        <a href="https://koorye.github.io/home/" target="_blank" rel="noopener noreferrer">Shihan Wu</a>.
        Author contributions: led the motivation, method, experiments, and figures; official author
        order follows the published paper.
        <a href="https://koorye.github.io/home/#publications" target="_blank" rel="noopener noreferrer">Contributions ↗</a>
      </p>
    </div>
  </footer>
</template>

<style scoped>
.footer {
  border-top: 1px solid var(--line);
  background: var(--paper);
}

.footer__inner {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  padding-block: 1.5rem 1.7rem;
}

.footer__copy {
  margin: 0;
  color: var(--ink-mute);
  font-size: 0.78rem;
}

.footer__links {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem 1.15rem;
}

.footer__links a {
  color: var(--ink-soft);
  font-size: 0.78rem;
  font-weight: 450;
}

.footer__links a:hover {
  color: var(--accent);
}

.footer__credit {
  flex-basis: 100%;
  margin: 0.1rem 0 0;
  color: var(--ink-mute);
  font-size: 0.72rem;
  line-height: 1.55;
}

.footer__credit a {
  color: var(--ink-soft);
  text-decoration: underline;
  text-underline-offset: 2px;
}

.footer__credit a:hover {
  color: var(--accent);
}

@media (max-width: 640px) {
  .footer__inner {
    flex-direction: column;
    align-items: flex-start;
    gap: 0.7rem;
    padding-block: 1.25rem 1.4rem;
  }

  .footer__credit {
    font-size: 0.7rem;
  }
}
</style>
