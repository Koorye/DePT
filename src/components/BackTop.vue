<script setup>
import { onBeforeUnmount, onMounted, ref } from 'vue'

const visible = ref(false)

const onScroll = () => {
  visible.value = window.scrollY > 900
}

const toTop = () => {
  window.scrollTo({ top: 0, behavior: 'smooth' })
}

onMounted(() => {
  onScroll()
  window.addEventListener('scroll', onScroll, { passive: true })
})

onBeforeUnmount(() => {
  window.removeEventListener('scroll', onScroll)
})
</script>

<template>
  <Transition name="backtop">
    <button v-if="visible" class="backtop" type="button" aria-label="Back to top" @click="toTop">
      <svg viewBox="0 0 16 16" aria-hidden="true">
        <path d="M8 13V3M3.5 7.5 8 3l4.5 4.5" fill="none" stroke="currentColor" stroke-width="1.4"
          stroke-linecap="round" stroke-linejoin="round" />
      </svg>
    </button>
  </Transition>
</template>

<style scoped>
.backtop {
  position: fixed;
  right: 1.1rem;
  bottom: 1.4rem;
  z-index: 150;
  display: flex;
  align-items: center;
  justify-content: center;
  width: 38px;
  height: 38px;
  border: 1px solid var(--line-strong);
  border-radius: 50%;
  background: rgba(255, 255, 255, 0.9);
  -webkit-backdrop-filter: blur(8px);
  backdrop-filter: blur(8px);
  box-shadow: var(--e-1);
  color: var(--ink-soft);
  cursor: pointer;
  transition: border-color var(--dur-2) var(--ease), color var(--dur-2) var(--ease),
    transform var(--dur-2) var(--ease);
}

.backtop:hover {
  border-color: var(--accent);
  color: var(--accent);
  transform: translateY(-2px);
}

.backtop svg {
  width: 14px;
  height: 14px;
}

.backtop-enter-active,
.backtop-leave-active {
  transition: opacity var(--dur-2) var(--ease), transform var(--dur-2) var(--ease);
}

.backtop-enter-from,
.backtop-leave-to {
  opacity: 0;
  transform: translateY(6px);
}
</style>
