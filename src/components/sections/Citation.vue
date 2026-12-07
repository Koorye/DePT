<script setup>
import { ref } from 'vue'
import SectionHead from '../SectionHead.vue'

const bibtex = `@inproceedings{zhang2024dept,
    title={DePT: Decoupled Prompt Tuning},
    author={Zhang, Ji and Wu, Shihan and Gao, Lianli and Shen, Heng Tao and Song, Jingkuan},
    booktitle={IEEE/CVF Conference on Computer Vision and Pattern Recognition},
    year={2024},
    pages={12924--12933}
}`

const copied = ref(false)
let timer = null

const fallbackCopy = () => {
  const area = document.createElement('textarea')
  area.value = bibtex
  area.setAttribute('readonly', '')
  area.style.position = 'fixed'
  area.style.opacity = '0'
  document.body.appendChild(area)
  area.select()
  document.execCommand('copy')
  document.body.removeChild(area)
}

const copy = async () => {
  try {
    await navigator.clipboard.writeText(bibtex)
  } catch {
    fallbackCopy()
  }
  copied.value = true
  clearTimeout(timer)
  timer = setTimeout(() => {
    copied.value = false
  }, 2000)
}
</script>

<template>
  <section id="citation" class="sec">
    <SectionHead
      index="05"
      kicker="Citation"
      title="BibTeX"
      lede="If DePT is useful in your work, please cite the CVPR 2024 paper."
    />

    <div class="cite">
      <div class="cite__bar">
        <span class="cite__file">dept.bib</span>
        <button class="cite__copy" type="button" @click="copy">
          <svg v-if="!copied" viewBox="0 0 16 16" aria-hidden="true">
            <rect x="5.5" y="5.5" width="8" height="8" rx="1" fill="none" stroke="currentColor"
              stroke-width="1.3" />
            <path d="M10.5 5.5v-2a1 1 0 0 0-1-1h-6a1 1 0 0 0-1 1v6a1 1 0 0 0 1 1h2" fill="none"
              stroke="currentColor" stroke-width="1.3" />
          </svg>
          <svg v-else viewBox="0 0 16 16" aria-hidden="true">
            <path d="M3 8.5 6.5 12 13 4.5" fill="none" stroke="currentColor" stroke-width="1.6"
              stroke-linecap="round" stroke-linejoin="round" />
          </svg>
          {{ copied ? 'Copied' : 'Copy' }}
        </button>
      </div>
      <pre class="cite__pre"><code>{{ bibtex }}</code></pre>
    </div>
    <p class="sr-only" aria-live="polite">{{ copied ? 'BibTeX copied to clipboard' : '' }}</p>
  </section>
</template>

<style scoped>
.cite {
  border: 1px solid var(--line-strong);
  border-radius: var(--r-sm);
  background: var(--paper);
  overflow: hidden;
}

.cite__bar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0.55rem 0.75rem 0.55rem 1rem;
  border-bottom: 1px solid var(--line);
  background: var(--surface);
}

.cite__file {
  color: var(--ink-mute);
  font-family: var(--ff-mono);
  font-size: 0.72rem;
  letter-spacing: 0.02em;
}

.cite__copy {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.32rem 0.6rem;
  border: 1px solid var(--line-strong);
  border-radius: var(--r-xs);
  background: var(--paper);
  color: var(--ink-soft);
  font-family: var(--ff-sans);
  font-size: 0.74rem;
  font-weight: 500;
  cursor: pointer;
  transition: border-color var(--dur-2) var(--ease), color var(--dur-2) var(--ease);
}

.cite__copy:hover {
  border-color: var(--accent);
  color: var(--accent);
}

.cite__copy svg {
  width: 12px;
  height: 12px;
}

.cite__pre {
  margin: 0;
  padding: 1.1rem 1.25rem;
  overflow-x: auto;
  color: var(--ink-body);
  font-family: var(--ff-mono);
  font-size: 0.8rem;
  line-height: 1.7;
  tab-size: 2;
}

.cite__pre code {
  font-family: inherit;
}
</style>
