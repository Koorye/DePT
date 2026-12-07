import { onBeforeUnmount, onMounted, ref } from 'vue'

/**
 * True while the cover still holds most of the viewport. Both side rails stay
 * out of the way over the cover, which is a title page rather than article.
 */
export function useHeroVisible() {
  const heroVisible = ref(true)
  let observer = null

  onMounted(() => {
    const hero = document.getElementById('top')
    if (!hero || typeof IntersectionObserver === 'undefined') return
    observer = new IntersectionObserver(
      ([entry]) => {
        heroVisible.value = entry.intersectionRatio > 0.5
      },
      { threshold: [0, 0.5, 1] },
    )
    observer.observe(hero)
  })

  onBeforeUnmount(() => {
    observer?.disconnect()
    observer = null
  })

  return heroVisible
}
