import { onBeforeUnmount, onMounted, ref } from 'vue'

/**
 * Tracks which section the reader is in. The probe sits a third of the way
 * down the viewport, so a section becomes current while it is being read
 * rather than when its heading disappears under the masthead.
 */
export function useActiveSection(sections, probeRatio = 0.35) {
  const active = ref(sections[0]?.id ?? '')
  let ticking = false

  const measure = () => {
    ticking = false
    const navH =
      parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--nav-h')) || 60
    const probe = window.scrollY + Math.max(navH + 80, window.innerHeight * probeRatio)

    let current = sections[0]?.id ?? ''
    for (const section of sections) {
      const el = document.getElementById(section.id)
      if (!el) continue
      const top = el.getBoundingClientRect().top + window.scrollY
      if (top <= probe) current = section.id
    }

    // The closing section never reaches the reading probe at maximum scroll,
    // because the footer sits below it. At the end of the document, hand both
    // rails over to that section explicitly.
    const atBottom =
      window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4
    if (atBottom) current = sections[sections.length - 1]?.id ?? current

    active.value = current
  }

  const onScroll = () => {
    if (ticking) return
    ticking = true
    requestAnimationFrame(measure)
  }

  onMounted(() => {
    measure()
    window.addEventListener('scroll', onScroll, { passive: true })
    window.addEventListener('resize', onScroll, { passive: true })
  })

  onBeforeUnmount(() => {
    window.removeEventListener('scroll', onScroll)
    window.removeEventListener('resize', onScroll)
  })

  return active
}
