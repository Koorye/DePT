<script setup>
defineProps({
  index: { type: String, required: true },
  kicker: { type: String, required: true },
  title: { type: String, required: true },
  lede: { type: String, default: '' },
})
</script>

<template>
  <header class="sec-head">
    <p class="sec-head__kicker">
      <span class="sec-head__dot" aria-hidden="true"></span>
      {{ index }} / {{ kicker }}
    </p>
    <h2 class="sec-head__title">{{ title }}</h2>
    <p v-if="lede" class="sec-head__lede">{{ lede }}</p>
  </header>
</template>
