<script setup>
/**
 * The notes rail: the right-hand counterpart of the contents.
 *
 * It glosses the vocabulary a section has just used. It follows the section
 * rather than the scroll position, so it reads as part of the page's typography
 * — no card, no fill, no rule beyond the hairline under its heading.
 */
import { computed } from 'vue'
import { useActiveSection } from '@/composables/useActiveSection'
import { useHeroVisible } from '@/composables/useHeroVisible'

const props = defineProps({
  sections: { type: Array, required: true },
})

const notes = {
  abstract: [
    {
      term: 'Base-New Tradeoff',
      gloss: 'The dilemma in prompt tuning: the better a model fits the base task, the worse it generalizes to new tasks.',
    },
    {
      term: 'Channel bias',
      gloss: 'Most feature channels are occupied by base-specific knowledge, so task-shared knowledge collapses during tuning.',
    },
    {
      term: 'Task-shared knowledge',
      gloss: 'The features that remain useful on unseen tasks; DePT tries to keep them intact in the original feature space.',
    },
  ],
  motivation: [
    {
      term: 'Channel Importance',
      gloss: 'A per-channel score measuring how much a feature channel matters for base versus new tasks.',
    },
    {
      term: 'Base / new tasks',
      gloss: 'Base classes are seen during prompt tuning; new classes are held out to test zero-shot generalization.',
    },
    {
      term: 'Channel bias',
      gloss: 'The collapse of task-shared channels into base-specific ones — the mechanism the paper identifies behind the tradeoff.',
    },
  ],
  method: [
    {
      term: 'CAT head',
      gloss: 'Channel Adjusted Transfer head — a channel-wise transform plus a linear classifier that isolates base-specific knowledge.',
    },
    {
      term: 'ITM head',
      gloss: 'Image-Text Matching head; it keeps task-shared knowledge in the original common feature space.',
    },
    {
      term: 'Test-time knowledge fusion',
      gloss: 'On the base task, the CAT-head and ITM-head predictions are fused at inference to use both kinds of knowledge.',
    },
    {
      term: 'Plug-and-play',
      gloss: 'DePT adds the CAT head during tuning and is orthogonal to existing prompt-tuning methods.',
    },
  ],
  experiments: [
    {
      term: 'Base / New / H',
      gloss: 'Accuracy on base classes, new classes, and their harmonic mean — the paper’s three base-to-new metrics.',
    },
    {
      term: 'VPT',
      gloss: 'Visual Prompt Tuning, one of the six prompt-tuning baselines enhanced by DePT.',
    },
    {
      term: '11 datasets',
      gloss: 'Image-classification benchmarks used for the base-to-new generalization experiments.',
    },
  ],
  analysis: [
    {
      term: 'Ablation',
      gloss: 'Component-wise test with CoOp on 11 datasets: CAT head, then test-time fusion, added one at a time.',
    },
    {
      term: 'λ (lambda)',
      gloss: 'The balance between the CAT and ITM losses; the paper finds λ = 0.7 best across datasets.',
    },
    {
      term: 'Cross-dataset',
      gloss: 'Train on ImageNet and test on ten other datasets, testing distribution shift rather than only new classes.',
    },
    {
      term: 'Failure case',
      gloss: 'OxfordPets is the main negative result; DePT does not clearly improve most baselines there.',
    },
  ],
  citation: [
    {
      term: 'BibTeX',
      gloss: 'The citation entry for the CVPR 2024 paper; copying it is a single click.',
    },
  ],
}

const active = useActiveSection(props.sections)
const heroVisible = useHeroVisible()

const current = computed(
  () => props.sections.find((section) => section.id === active.value) ?? props.sections[0],
)
const currentNumber = computed(() => {
  const index = props.sections.findIndex((section) => section.id === current.value?.id)
  return index >= 0 ? String(index + 1).padStart(2, '0') : ''
})
const currentNotes = computed(() => notes[active.value] ?? [])
</script>

<template>
  <aside
    class="notes"
    :data-hidden="heroVisible ? 'true' : 'false'"
    :aria-hidden="heroVisible ? 'true' : 'false'"
    aria-label="Notes"
  >
    <p class="notes__label">Notes</p>
    <p class="notes__ctx">
      <span v-if="currentNumber" class="notes__num">{{ currentNumber }}</span>
      {{ current?.label }}
    </p>

    <dl :key="active" class="notes__list">
      <div v-for="note in currentNotes" :key="note.term" class="notes__item">
        <dt class="notes__term">{{ note.term }}</dt>
        <dd class="notes__gloss">{{ note.gloss }}</dd>
      </div>
    </dl>
  </aside>
</template>

<style scoped>
.notes {
  position: fixed;
  right: max(1.25rem, calc(50% - var(--article-w) / 2 - var(--toc-w) - var(--toc-gap)));
  top: calc(var(--nav-h) + 2.8rem);
  z-index: 40;
  width: var(--toc-w);
  max-height: calc(100vh - var(--nav-h) - 3.6rem);
  overflow-y: auto;
  scrollbar-width: none;
  transition: opacity var(--dur-3) var(--ease), transform var(--dur-3) var(--ease);
}

.notes::-webkit-scrollbar {
  display: none;
}

.notes[data-hidden='true'] {
  opacity: 0;
  transform: translateY(-0.4rem);
  pointer-events: none;
}

.notes__label {
  margin: 0 0 1rem;
  color: var(--ink-mute);
  font-size: 0.6875rem;
  font-weight: 500;
  letter-spacing: 0.18em;
  text-transform: uppercase;
}

.notes__ctx {
  display: flex;
  align-items: baseline;
  gap: 0.45em;
  margin: 0;
  padding-bottom: 0.6rem;
  border-bottom: 1px solid var(--line);
  color: var(--ink-soft);
  font-family: var(--ff-mono);
  font-size: 0.66rem;
  letter-spacing: 0.1em;
  line-height: 1.4;
  text-transform: uppercase;
}

.notes__num {
  color: var(--ink-mute);
}

.notes__list {
  margin: 0.85rem 0 0;
  animation: notes-in var(--dur-2) var(--ease) both;
}

@keyframes notes-in {
  from {
    opacity: 0;
    transform: translateY(2px);
  }
  to {
    opacity: 1;
    transform: none;
  }
}

.notes__item + .notes__item {
  margin-top: 0.9rem;
}

.notes__term {
  margin: 0 0 0.16rem;
  color: var(--ink);
  font-size: var(--fs-micro);
  font-weight: 620;
  letter-spacing: -0.005em;
  line-height: 1.4;
}

.notes__gloss {
  margin: 0;
  color: var(--ink-soft);
  font-size: var(--fs-micro);
  line-height: 1.55;
  text-wrap: pretty;
}

@media (max-width: 1359px) {
  .notes {
    display: none;
  }
}

@media (prefers-reduced-motion: reduce) {
  .notes__list {
    animation: none;
  }
}
</style>
