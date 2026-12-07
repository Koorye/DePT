<script setup>
/**
 * The contents rail. On wide screens it is fixed in the left gutter, level
 * with the article and outside its measure; below 1360px it folds into a
 * compact horizontal strip pinned under the masthead.
 */
import { nextTick, ref, watch } from 'vue'
import { useActiveSection } from '@/composables/useActiveSection'
import { useHeroVisible } from '@/composables/useHeroVisible'

const props = defineProps({
  sections: { type: Array, required: true },
})

const active = useActiveSection(props.sections)
const heroVisible = useHeroVisible()
const tocEl = ref(null)

// On narrow screens the contents is a horizontal strip; keep the active
// entry in view as the reader scrolls.
watch(active, async (id) => {
  await nextTick()
  if (!window.matchMedia('(max-width: 1359px)').matches) return
  const link = tocEl.value?.querySelector(`a[href="#${id}"]`)
  if (link) {
    const left =
      link.getBoundingClientRect().left -
      tocEl.value.getBoundingClientRect().left +
      tocEl.value.scrollLeft
    tocEl.value.scrollTo({ left: Math.max(0, left - 24), behavior: 'smooth' })
  }
})
</script>

<template>
  <aside
    ref="tocEl"
    class="toc"
    :data-hidden="heroVisible ? 'true' : 'false'"
    aria-label="Contents"
  >
    <p class="toc__label">Contents</p>
    <nav class="toc__nav">
      <a
        v-for="(section, index) in sections"
        :key="section.id"
        :href="`#${section.id}`"
        class="toc__link"
        :class="{ 'is-active': active === section.id }"
        :aria-current="active === section.id ? 'true' : undefined"
      >
        <span class="toc__num">{{ String(index + 1).padStart(2, '0') }}</span>
        <span class="toc__name">{{ section.label }}</span>
      </a>
    </nav>
  </aside>
</template>

<style scoped>
.toc {
  position: fixed;
  left: max(1.25rem, calc(50% - var(--article-w) / 2 - var(--toc-w) - var(--toc-gap)));
  top: calc(var(--nav-h) + 2.8rem);
  z-index: 40;
  width: var(--toc-w);
  transition: opacity var(--dur-3) var(--ease), transform var(--dur-3) var(--ease);
}

.toc[data-hidden='true'] {
  opacity: 0;
  transform: translateY(-0.4rem);
  pointer-events: none;
}

.toc__label {
  margin: 0 0 1rem;
  color: var(--ink-mute);
  font-size: 0.6875rem;
  font-weight: 500;
  letter-spacing: 0.18em;
  text-transform: uppercase;
}

.toc__nav {
  display: flex;
  flex-direction: column;
  gap: 0.1rem;
}

.toc__link {
  display: flex;
  align-items: baseline;
  gap: 0.55rem;
  padding: 0.42rem 0;
  color: var(--ink-soft);
  font-size: 0.93rem;
  line-height: 1.45;
  white-space: nowrap;
  transition: color var(--dur-2) var(--ease);
}

.toc__link:hover {
  color: var(--ink);
  text-decoration: none;
}

.toc__link.is-active {
  color: var(--accent);
  font-weight: 560;
}

.toc__num {
  color: var(--ink-mute);
  font-family: var(--ff-mono);
  font-size: 0.7rem;
  font-variant-numeric: tabular-nums;
}

.toc__link.is-active .toc__num {
  color: var(--accent);
}

@media (max-width: 1359px) {
  .toc {
    position: sticky;
    top: var(--nav-h);
    left: auto;
    z-index: 90;
    display: flex;
    align-items: center;
    gap: 1rem;
    width: auto;
    margin-bottom: 0.5rem;
    padding: 0.55rem 0;
    background: rgba(255, 255, 255, 0.94);
    -webkit-backdrop-filter: blur(10px);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--line);
    overflow-x: auto;
    scrollbar-width: none;
    transition: none;
  }

  .toc::-webkit-scrollbar {
    display: none;
  }

  .toc[data-hidden='true'] {
    opacity: 1;
    transform: none;
    pointer-events: auto;
  }

  .toc__label {
    display: none;
  }

  .toc__nav {
    flex-direction: row;
    gap: 1.15rem;
  }

  .toc__link {
    padding: 0.2rem 0;
    border-bottom: 1px solid transparent;
    font-size: 0.82rem;
  }

  .toc__link.is-active {
    border-bottom-color: var(--accent);
  }
}
</style>
