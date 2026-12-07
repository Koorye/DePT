<script setup>
import SiteNav from './components/SiteNav.vue'
import Hero from './components/Hero.vue'
import SiteToc from './components/SiteToc.vue'
import SiteNotes from './components/SiteNotes.vue'
import Poster from './components/sections/Poster.vue'
import Abstract from './components/sections/Abstract.vue'
import Motivation from './components/sections/Motivation.vue'
import Method from './components/sections/Method.vue'
import Experiments from './components/sections/Experiments.vue'
import Citation from './components/sections/Citation.vue'
import Footer from './components/sections/Footer.vue'
import BackTop from './components/BackTop.vue'
import { PAPER_ACTIONS } from './data/paper'

const sections = [
  { id: 'poster', label: 'Poster' },
  { id: 'abstract', label: 'Abstract' },
  { id: 'motivation', label: 'Motivation' },
  { id: 'method', label: 'Method' },
  { id: 'experiments', label: 'Experiments' },
  { id: 'citation', label: 'BibTeX' },
]
</script>

<template>
  <SiteNav project="DePT" venue="CVPR 2024" :actions="PAPER_ACTIONS" />

  <main>
    <Hero />

    <div class="shell doc">
      <SiteToc :sections="sections" />
      <div class="doc__body">
        <Poster />
        <Abstract />
        <Motivation />
        <Method />
        <Experiments />
        <Citation />
      </div>
      <SiteNotes :sections="sections" />
    </div>
  </main>

  <Footer />
  <BackTop />
</template>
