<script setup>
/**
 * The cover: title block and authors, then the key numbers, the news line
 * and the paper actions underneath. DePT has no overview film.
 */
import HeroPoster from './HeroPoster.vue'
import { PAPER_ACTIONS } from '../data/paper'

const authors = [
  { name: 'Ji Zhang', flag: '1*', href: 'https://github.com' },
  { name: 'Shihan Wu', flag: '1*', href: 'https://Koorye.github.io/' },
  { name: 'Lianli Gao', flag: '2', href: 'https://github.com' },
  { name: 'Heng Tao Shen', flag: '3', href: 'https://github.com' },
  { name: 'Jingkuan Song', flag: '3,1†', href: 'https://github.com' },
]

const affiliations = [
  { flag: '1', name: 'University of Electronic Science and Technology of China' },
  { flag: '2', name: 'Shenzhen Institute for Advanced Study, UESTC' },
  { flag: '3', name: 'Tongji University' },
]

const actions = PAPER_ACTIONS

const news = [
  {
    date: 'Feb 27, 2024',
    text: 'Our paper has been accepted by CVPR 2024.',
    href: 'https://arxiv.org/abs/2309.07439',
    hot: true,
  },
  {
    date: 'Nov 5, 2023',
    text: 'Training and evaluation code for DePT is released.',
    href: 'https://github.com/Koorye/DePT',
  },
  {
    date: 'Sep 14, 2023',
    text: 'The paper is now available on arXiv.',
    href: 'https://arxiv.org/abs/2309.07439',
  },
]

const stats = [
  {
    value: '6',
    label: 'PT Baselines Enhanced',
    sub: 'CoOp · CoCoOp · KgCoOp · MaPLe · VPT · PromptSRC',
  },
  { value: '+2.05%', label: 'New-Task Accuracy', sub: 'up to, vs. baseline' },
  { value: '+2.11%', label: 'Harmonic Mean', sub: 'on the CoOp baseline' },
  { value: '11', label: 'Datasets', sub: 'image classification benchmarks' },
]
</script>

<template>
  <section id="top" class="hero">
    <div class="hero__inner shell">
      <p class="hero__eyebrow">CVPR 2024 · Prompt Tuning for Vision-Language Models</p>

      <h1 class="hero__title">DePT: Decoupled Prompt Tuning</h1>

      <p class="hero__authors">
        <a v-for="author in authors" :key="author.name" :href="author.href">
          {{ author.name }}<sup>{{ author.flag }}</sup>
        </a>
      </p>

      <p class="hero__affiliations">
        <span v-for="affiliation in affiliations" :key="affiliation.flag">
          <sup>{{ affiliation.flag }}</sup>{{ affiliation.name }}
        </span>
      </p>

      <p class="hero__notes">*Equal contribution &nbsp;·&nbsp; †Corresponding author</p>
    </div>

    <HeroPoster
      alt="DePT overview poster"
      :width="2000"
      :height="1212"
      caption="The full argument, method and results on one CVPR 2024 sheet."
    />

    <div class="stats shell" aria-label="Key results">
      <div v-for="stat in stats" :key="stat.label" class="stat">
        <p class="stat__value">{{ stat.value }}</p>
        <p class="stat__label">{{ stat.label }}</p>
        <p class="stat__sub">{{ stat.sub }}</p>
      </div>
    </div>

    <div class="hero__inner shell hero__below">
      <details class="news">
        <summary class="news__summary">
          <span class="news__tag">News</span>
          <span class="news__latest">
            <span class="news__date">{{ news[0].date }}</span>
            {{ news[0].text }}
          </span>
          <span class="news__toggle">
            All updates
            <svg viewBox="0 0 12 8" aria-hidden="true">
              <path d="M1 1.5 6 6.5 11 1.5" fill="none" stroke="currentColor" stroke-width="1.4"
                stroke-linecap="round" stroke-linejoin="round" />
            </svg>
          </span>
        </summary>
        <ul class="news__list">
          <li v-for="item in news" :key="item.date + item.text">
            <span class="news__date">{{ item.date }}</span>
            <a :href="item.href" target="_blank" rel="noopener noreferrer">
              <span v-if="item.hot" class="news__hot" aria-hidden="true"></span>{{ item.text }}
            </a>
          </li>
        </ul>
      </details>

      <div class="hero__actions">
        <a
          v-for="action in actions"
          :key="action.name"
          class="btn"
          :class="{ 'btn--primary': action.primary }"
          :href="action.href"
          target="_blank"
          rel="noopener noreferrer"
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
          {{ action.name }}
        </a>
      </div>
    </div>
  </section>
</template>

<style scoped>
.hero {
  position: relative;
  overflow: hidden;
  padding-top: clamp(2.4rem, 5vw, 3.8rem);
  padding-bottom: clamp(2.4rem, 4vw, 3.4rem);
  border-bottom: 1px solid var(--line);
  background:
    radial-gradient(900px 420px at 50% -12%, #dfeef9 0%, rgba(223, 238, 249, 0) 68%),
    linear-gradient(180deg, #eef5fb 0%, #f8fbfe 48%, #ffffff 100%);
}

.hero__inner {
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
}

.hero__eyebrow {
  margin: 0 0 1.15rem;
  color: var(--accent);
  font-size: 0.7rem;
  font-weight: 500;
  letter-spacing: 0.16em;
  text-transform: uppercase;
}

.hero__title {
  max-width: 1000px;
  font-size: var(--fs-h1);
  font-weight: 500;
  line-height: 1.06;
  letter-spacing: -0.035em;
}

.hero__authors {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 0.15rem 0.7rem;
  max-width: 960px;
  margin: 1.7rem 0 0;
  color: var(--ink-body);
  font-size: 1rem;
  line-height: 1.7;
}

.hero__authors a {
  color: var(--ink-body);
}

.hero__authors a:hover {
  color: var(--accent);
}

.hero__authors sup,
.hero__affiliations sup {
  margin-left: 1px;
  color: var(--ink-mute);
  font-size: 0.62em;
  font-weight: 400;
}

.hero__affiliations {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 0.2rem 1.3rem;
  margin: 0.85rem 0 0;
  color: var(--ink-soft);
  font-size: 0.82rem;
  line-height: 1.6;
}

.hero__notes {
  margin: 0.55rem 0 0;
  color: var(--ink-mute);
  font-size: 0.72rem;
  letter-spacing: 0.02em;
}

.hero__actions {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 0.6rem;
  margin-top: 1.7rem;
}

.news {
  width: min(780px, 100%);
  margin-top: 1.9rem;
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  text-align: left;
}

.news__summary {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  padding: 0.68rem 0.1rem;
  list-style: none;
  cursor: pointer;
  user-select: none;
}

.news__summary::-webkit-details-marker {
  display: none;
}

.news__tag {
  flex-shrink: 0;
  padding: 0.1rem 0.42rem;
  border: 1px solid rgba(31, 95, 150, 0.24);
  border-radius: var(--r-xs);
  background: var(--accent-tint);
  color: var(--accent);
  font-size: 0.64rem;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  line-height: 1.6;
}

.news__latest {
  flex: 1;
  min-width: 0;
  color: var(--ink-soft);
  font-size: 0.85rem;
  line-height: 1.5;
}

.news__date {
  margin-right: 0.5rem;
  color: var(--ink-mute);
  font-size: 0.78rem;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}

.news__toggle {
  display: inline-flex;
  align-items: center;
  gap: 0.3rem;
  flex-shrink: 0;
  color: var(--accent);
  font-size: 0.74rem;
  font-weight: 500;
  white-space: nowrap;
}

.news__toggle svg {
  width: 9px;
  height: 6px;
  transition: transform var(--dur-2) var(--ease);
}

.news[open] .news__toggle svg {
  transform: rotate(180deg);
}

.news__list {
  margin: 0;
  padding: 0 0 0.55rem;
  list-style: none;
}

.news__list li {
  display: grid;
  grid-template-columns: 92px minmax(0, 1fr);
  gap: 0.5rem;
  padding: 0.5rem 0.1rem;
  border-top: 1px solid var(--line);
  font-size: 0.83rem;
  line-height: 1.5;
}

.news__list a {
  color: var(--ink-soft);
}

.news__list a:hover {
  color: var(--accent);
}

.news__hot {
  display: inline-block;
  width: 5px;
  height: 5px;
  margin-right: 0.45rem;
  border-radius: 50%;
  background: var(--rose);
  vertical-align: 0.15em;
}

.stats {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  margin-top: clamp(2rem, 4vw, 3rem);
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
}

.stat {
  padding: 1.15rem 1.5rem;
  border-left: 1px solid var(--line);
  text-align: left;
}

.stat:first-child {
  padding-left: 0;
  border-left: 0;
}

.stat__value {
  margin: 0;
  color: var(--ink);
  font-family: var(--ff-display);
  font-size: var(--fs-stat);
  font-weight: 500;
  letter-spacing: -0.035em;
  line-height: 1.1;
  font-variant-numeric: tabular-nums;
}

.stat__label {
  margin: 0.5rem 0 0;
  color: var(--ink);
  font-size: 0.9rem;
  line-height: 1.4;
}

.stat__sub {
  margin: 0.18rem 0 0;
  color: var(--ink-mute);
  font-size: 0.76rem;
  line-height: 1.45;
}

.hero__below {
  margin-top: 0;
}

@media (max-width: 900px) {
  .stats {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }

  .stat {
    padding: 1rem 1.2rem;
  }

  .stat:nth-child(odd) {
    padding-left: 0;
    border-left: 0;
  }

  .stat:nth-child(n + 3) {
    border-top: 1px solid var(--line);
  }
}

@media (max-width: 640px) {
  .hero {
    padding-top: 2rem;
  }

  .hero__title {
    font-size: 1.95rem;
  }

  .hero__authors {
    font-size: 0.9rem;
    margin-top: 1.3rem;
  }

  .hero__affiliations {
    font-size: 0.76rem;
  }

  .news__summary {
    flex-wrap: wrap;
    align-items: center;
    row-gap: 0.35rem;
  }

  .news__tag {
    order: 0;
  }

  .news__toggle {
    order: 1;
    margin-left: auto;
  }

  .news__latest {
    order: 2;
    flex-basis: 100%;
  }

  .news__list li {
    grid-template-columns: minmax(0, 1fr);
    gap: 0.1rem;
  }

  .stat:nth-child(odd) {
    padding-left: 0;
  }

  .stat:nth-child(even) {
    padding-left: 1rem;
  }

  .stat__value {
    font-size: 1.8rem;
  }

  .stat__label {
    font-size: 0.84rem;
  }

  .stat__sub {
    font-size: 0.72rem;
  }
}
</style>
