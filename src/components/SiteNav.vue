<script setup>
/**
 * Shared masthead for every project page.
 *
 * Brand at the left, the two destinations every project page shares
 * ("Homepage" and "More Research") centred in the bar, venue at the
 * right. A hairline along the bottom fills as the document is read.
 */
import { onBeforeUnmount, onMounted, ref } from 'vue'

defineProps({
  project: { type: String, required: true },
  venue: { type: String, default: '' },
  actions: { type: Array, default: () => [] },
})

const homepage = 'https://koorye.github.io/home/'
const allPublications = 'https://koorye.github.io/home/#publications'

const papers = [
  {
    name: 'HumanCOIN: 12,500-Hour Egocentric Manipulation Dataset',
    venue: '2026',
    link: 'https://flagopen.github.io/HumanCOIN/',
  },
  {
    name: 'RoboCOIN: Open-Sourced Bimanual Robotic Data Collection',
    venue: '2025',
    link: 'https://flagopen.github.io/RoboCOIN/',
  },
  {
    name: 'Policy Contrastive Decoding for Robotic Foundation Models',
    venue: 'ICLR 2026',
    link: 'https://koorye.github.io/PCD/',
  },
  {
    name: 'InSpire: VLA Models with Intrinsic Spatial Reasoning',
    venue: 'ICRA 2026',
    link: 'https://koorye.github.io/Inspire/',
  },
  {
    name: 'Skip Tuning: Pre-trained VLMs are Effective Adapters Themselves',
    venue: 'CVPR 2025',
    link: 'https://koorye.github.io/SkipTuning/',
  },
  {
    name: 'A Closer Look at Conditional Prompt Tuning for VLMs',
    venue: 'IJCV 2026',
    link: 'https://github.com/Koorye/CaPT/',
  },
  {
    name: 'DePT: Decoupled Prompt Tuning',
    venue: 'CVPR 2024',
    link: 'https://koorye.github.io/DePT/',
  },
]

const open = ref(false)
const progress = ref(0)
const moreWrap = ref(null)

const openMenu = () => {
  open.value = true
}

const close = () => {
  open.value = false
}

const onPointerDown = (event) => {
  if (!open.value) return
  if (!moreWrap.value?.contains(event.target)) close()
}

const onKeydown = (event) => {
  if (event.key === 'Escape' && open.value) close()
}

const onFocusOut = (event) => {
  if (!moreWrap.value?.contains(event.relatedTarget)) close()
}

const onScroll = () => {
  const doc = document.documentElement
  const max = doc.scrollHeight - window.innerHeight
  progress.value = max > 0 ? Math.min(1, window.scrollY / max) : 0
}

onMounted(() => {
  onScroll()
  window.addEventListener('scroll', onScroll, { passive: true })
  window.addEventListener('pointerdown', onPointerDown)
  window.addEventListener('keydown', onKeydown)
})

onBeforeUnmount(() => {
  window.removeEventListener('scroll', onScroll)
  window.removeEventListener('pointerdown', onPointerDown)
  window.removeEventListener('keydown', onKeydown)
})
</script>

<template>
  <header class="nav">
    <div class="nav__inner">
      <a class="nav__brand" href="#top" :aria-label="`${project} — back to top`">
        {{ project }}
      </a>

      <nav class="nav__center" aria-label="Project">
        <a class="nav__link" :href="homepage">Homepage</a>
        <span class="nav__sep" aria-hidden="true"></span>

        <div
          ref="moreWrap"
          class="nav__more"
          @mouseenter="open = true"
          @mouseleave="close"
          @focusout="onFocusOut"
        >
          <button
            class="nav__link nav__link--button"
            type="button"
            :aria-expanded="open"
            aria-haspopup="true"
            @click="openMenu"
          >
            More Research
            <svg class="nav__chevron" :class="{ 'is-open': open }" viewBox="0 0 12 8" aria-hidden="true">
              <path d="M1 1.5 6 6.5 11 1.5" fill="none" stroke="currentColor" stroke-width="1.4"
                stroke-linecap="round" stroke-linejoin="round" />
            </svg>
          </button>

          <div class="nav__menu" :class="{ 'is-open': open }">
            <div class="nav__panel" role="menu" aria-label="More research">
              <p class="nav__panel-label">More research</p>
              <a
                v-for="paper in papers"
                :key="paper.name"
                class="paper"
                role="menuitem"
                :href="paper.link"
                @click="close"
              >
                <span class="paper__name">{{ paper.name }}</span>
                <span class="paper__venue">{{ paper.venue }}</span>
              </a>
              <a class="nav__all" :href="allPublications" @click="close">
                All publications
                <svg viewBox="0 0 12 12" aria-hidden="true">
                  <path d="M2 10 10 2M4 2h6v6" fill="none" stroke="currentColor" stroke-width="1.3"
                    stroke-linecap="round" stroke-linejoin="round" />
                </svg>
              </a>
            </div>
          </div>
        </div>
      </nav>

      <div class="nav__right">
        <nav v-if="actions.length" class="nav__actions" aria-label="Paper">
          <a
            v-for="action in actions"
            :key="action.name"
            class="nav__action"
            :href="action.href"
            target="_blank"
            rel="noopener noreferrer"
            :title="action.name"
            :aria-label="action.name"
          >
            <svg v-if="action.icon === 'external'" viewBox="0 0 16 16" aria-hidden="true">
              <path d="M6 3h7v7M13 3 4 12" fill="none" stroke="currentColor" stroke-width="1.5"
                stroke-linecap="round" stroke-linejoin="round" />
            </svg>
            <svg v-else-if="action.icon === 'document'" viewBox="0 0 16 16" aria-hidden="true">
              <path d="M4 1.8h5l3 3v9.4H4zM9 1.8v3h3" fill="none" stroke="currentColor"
                stroke-width="1.4" stroke-linejoin="round" />
            </svg>
            <svg v-else viewBox="0 0 16 16" aria-hidden="true">
              <path d="M6 4 2.5 8 6 12M10 4l3.5 4-3.5 4" fill="none" stroke="currentColor"
                stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" />
            </svg>
            <span class="nav__action-text">{{ action.name }}</span>
          </a>
        </nav>

        <span v-if="venue" class="nav__venue">{{ venue }}</span>
      </div>
    </div>

    <span class="nav__progress" :style="{ transform: `scaleX(${progress})` }" aria-hidden="true"></span>
  </header>
</template>

<style scoped>
.nav {
  position: fixed;
  inset: 0 0 auto;
  z-index: 200;
  height: var(--nav-h);
  background: rgba(255, 255, 255, 0.9);
  -webkit-backdrop-filter: saturate(180%) blur(12px);
  backdrop-filter: saturate(180%) blur(12px);
  border-bottom: 1px solid var(--line);
}

.nav__inner {
  position: relative;
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto minmax(0, 1fr);
  align-items: center;
  height: 100%;
  width: min(100% - var(--gutter) * 2, var(--shell));
  margin-inline: auto;
}

.nav__brand {
  justify-self: start;
  font-family: var(--ff-display);
  font-size: 1.02rem;
  font-weight: 600;
  letter-spacing: -0.02em;
  color: var(--ink);
  white-space: nowrap;
}

.nav__brand:hover {
  color: var(--ink);
  text-decoration: none;
}

/* The shared destinations sit on the page's centre line: the grid gives
   the brand and the venue equal columns around a centred middle track. */
.nav__center {
  justify-self: center;
  display: flex;
  align-items: center;
  gap: 0.85rem;
  white-space: nowrap;
}

.nav__link {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.35rem 0;
  border: 0;
  background: none;
  color: var(--ink-soft);
  font-family: var(--ff-sans);
  font-size: 0.9rem;
  font-weight: 450;
  letter-spacing: 0.005em;
  line-height: 1.4;
  cursor: pointer;
  transition: color var(--dur-2) var(--ease);
}

.nav__link:hover {
  color: var(--accent);
  text-decoration: none;
}

.nav__sep {
  width: 1px;
  height: 12px;
  background: var(--line-strong);
}

.nav__link--button {
  padding-right: 0.1rem;
}

.nav__chevron {
  width: 10px;
  height: 7px;
  margin-top: 1px;
  transition: transform var(--dur-2) var(--ease);
}

.nav__chevron.is-open {
  transform: rotate(180deg);
}

.nav__more {
  position: relative;
}

/* Transparent bridge keeps hover alive between trigger and panel. */
.nav__menu {
  position: absolute;
  top: 100%;
  left: 50%;
  z-index: 210;
  width: min(580px, calc(100vw - 2rem));
  padding-top: 14px;
  transform: translateX(-50%);
  opacity: 0;
  visibility: hidden;
  pointer-events: none;
  transition: opacity var(--dur-2) var(--ease), transform var(--dur-2) var(--ease),
    visibility var(--dur-2);
}

.nav__menu.is-open {
  opacity: 1;
  visibility: visible;
  pointer-events: auto;
  transform: translate(-50%, 2px);
}

.nav__panel {
  padding: 0.55rem;
  white-space: normal;
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  background: var(--paper);
  box-shadow: var(--e-3);
}

.nav__panel-label {
  margin: 0;
  padding: 0.5rem 0.75rem 0.45rem;
  color: var(--ink-mute);
  font-size: 0.6875rem;
  font-weight: 500;
  letter-spacing: 0.13em;
  text-transform: uppercase;
}

.paper {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: baseline;
  gap: 1rem;
  padding: 0.62rem 0.75rem;
  border-radius: var(--r-xs);
  color: var(--ink-body);
  transition: background var(--dur-1) var(--ease), color var(--dur-1) var(--ease);
}

.paper:hover {
  background: var(--surface);
  color: var(--ink);
  text-decoration: none;
}

.paper__name {
  font-size: 0.9rem;
  line-height: 1.45;
}

.paper__venue {
  color: var(--ink-mute);
  font-size: 0.7rem;
  font-weight: 500;
  letter-spacing: 0.04em;
  white-space: nowrap;
}

.paper:hover .paper__venue {
  color: var(--accent);
}

.nav__all {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-top: 0.3rem;
  padding: 0.65rem 0.75rem 0.55rem;
  border-top: 1px solid var(--line);
  color: var(--accent);
  font-size: 0.8rem;
  font-weight: 500;
}

.nav__all:hover {
  text-decoration: none;
  color: var(--accent-deep);
}

.nav__all svg {
  width: 11px;
  height: 11px;
}

.nav__right {
  justify-self: end;
  display: flex;
  align-items: center;
  gap: 0.9rem;
}

.nav__actions {
  display: flex;
  align-items: center;
  gap: 0.8rem;
}

.nav__action {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  color: var(--ink-soft);
  font-size: 0.8rem;
  font-weight: 450;
  line-height: 1;
  white-space: nowrap;
  transition: color var(--dur-2) var(--ease);
}

.nav__action:hover {
  color: var(--accent);
  text-decoration: none;
}

.nav__action svg {
  width: 12px;
  height: 12px;
  flex: none;
}

.nav__venue {
  padding: 0.16rem 0.42rem;
  border: 1px solid rgba(31, 95, 150, 0.22);
  border-radius: var(--r-xs);
  background: var(--accent-tint);
  color: var(--accent);
  font-size: 0.65rem;
  font-weight: 500;
  letter-spacing: 0.09em;
  line-height: 1.55;
  text-transform: uppercase;
  white-space: nowrap;
}

.nav__progress {
  position: absolute;
  left: 0;
  bottom: -1px;
  width: 100%;
  height: 2px;
  background: var(--accent);
  transform-origin: 0 50%;
  transform: scaleX(0);
  transition: transform 80ms linear;
}

@media (max-width: 1050px) {
  .nav__action-text {
    display: none;
  }

  .nav__action {
    gap: 0;
  }
}

@media (max-width: 560px) {
  .nav__actions {
    display: none;
  }

  .nav__right {
    gap: 0;
  }
}

@media (max-width: 640px) {
  .nav__inner {
    width: calc(100% - 1.5rem);
  }

  .nav__center {
    gap: 0.65rem;
  }

  .nav__link {
    font-size: 0.82rem;
  }

  .nav__brand {
    font-size: 0.95rem;
  }

  /* Anchored to the masthead (the button's wrapper is static here) so the
     panel can use the viewport width without fighting the bar's transform. */
  .nav__more {
    position: static;
  }

  .nav__menu {
    top: 100%;
    left: 50%;
    width: calc(100vw - 1.5rem);
    padding-top: 0.5rem;
    transform: translateX(-50%);
  }

  .nav__menu.is-open {
    transform: translate(-50%, 2px);
  }

  .nav__panel {
    max-height: calc(100vh - var(--nav-h) - 1rem);
    overflow-y: auto;
  }
}
@media (max-width: 380px) {
  .nav__center {
    gap: 0.45rem;
  }

  .nav__link {
    font-size: 0.76rem;
  }

  .nav__brand {
    font-size: 0.88rem;
  }

  .nav__venue {
    padding: 0.12rem 0.34rem;
    font-size: 0.6rem;
  }
}

@media (max-width: 340px) {
  .nav__center {
    gap: 0.35rem;
  }

  .nav__link {
    font-size: 0.72rem;
  }

  .nav__venue {
    padding: 0.1rem 0.28rem;
    font-size: 0.56rem;
    letter-spacing: 0.06em;
  }
}

</style>
