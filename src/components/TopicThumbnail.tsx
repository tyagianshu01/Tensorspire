import { getTopicTheme } from './topicTheme'

type TopicVisualProps = {
  topic: string
  size?: number
  className?: string
}

export function TrackIllustration({
  trackId,
  className = '',
}: {
  trackId: string
  className?: string
}) {
  if (trackId === 'numpy-linalg') {
    return (
      <svg
        width="44"
        height="44"
        viewBox="0 0 44 44"
        fill="none"
        className={className}
        aria-hidden="true"
      >
        <rect x="2" y="2" width="40" height="40" rx="10" fill="#F1F5F9" />
        <path d="M13 11H10V33H13" stroke="#0F172A" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" />
        <path d="M31 11H34V33H31" stroke="#0F172A" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" />
        <circle cx="16.5" cy="16" r="2" fill="#0F172A" />
        <circle cx="22" cy="16" r="2" fill="#CBD5E1" />
        <circle cx="27.5" cy="16" r="2" fill="#CBD5E1" />
        <circle cx="16.5" cy="22" r="2" fill="#CBD5E1" />
        <circle cx="22" cy="22" r="2" fill="#059669" />
        <circle cx="27.5" cy="22" r="2" fill="#CBD5E1" />
        <circle cx="16.5" cy="28" r="2" fill="#CBD5E1" />
        <circle cx="22" cy="28" r="2" fill="#CBD5E1" />
        <circle cx="27.5" cy="28" r="2" fill="#0F172A" />
      </svg>
    )
  }

  if (trackId === 'stats-metrics') {
    return (
      <svg
        width="44"
        height="44"
        viewBox="0 0 44 44"
        fill="none"
        className={className}
        aria-hidden="true"
      >
        <rect x="2" y="2" width="40" height="40" rx="10" fill="#F1F5F9" />
        <line x1="9" y1="33" x2="35" y2="33" stroke="#CBD5E1" strokeWidth="1.5" strokeLinecap="round" />
        <line x1="11" y1="33" x2="33" y2="11" stroke="#94A3B8" strokeDasharray="3 3" strokeWidth="1.25" />
        <path
          d="M11 33C13 21 20 13 33 11"
          stroke="#0F172A"
          strokeWidth="2.2"
          strokeLinecap="round"
        />
        <circle cx="19" cy="19.5" r="2.5" fill="#059669" stroke="#FFFFFF" strokeWidth="1.5" />
      </svg>
    )
  }

  if (trackId === 'ml-optimization') {
    return (
      <svg
        width="44"
        height="44"
        viewBox="0 0 44 44"
        fill="none"
        className={className}
        aria-hidden="true"
      >
        <rect x="2" y="2" width="40" height="40" rx="10" fill="#F1F5F9" />
        <ellipse cx="22" cy="22" rx="13" ry="9.5" stroke="#CBD5E1" strokeWidth="1.35" />
        <ellipse cx="22" cy="22" rx="8.5" ry="6" stroke="#94A3B8" strokeWidth="1.35" />
        <path
          d="M11 13L16.5 17.5L20 20.5L22 22"
          stroke="#0F172A"
          strokeWidth="1.9"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <circle cx="11" cy="13" r="2" fill="#0F172A" />
        <circle cx="22" cy="22" r="2.5" fill="#059669" stroke="#FFFFFF" strokeWidth="1.25" />
      </svg>
    )
  }

  return (
    <svg
      width="44"
      height="44"
      viewBox="0 0 44 44"
      fill="none"
      className={className}
      aria-hidden="true"
    >
      <rect x="2" y="2" width="40" height="40" rx="10" fill="#F1F5F9" />
      <circle cx="18" cy="22" r="7.5" fill="#FFFFFF" fillOpacity="0.9" stroke="#0F172A" strokeWidth="1.7" />
      <circle cx="26" cy="22" r="7.5" fill="#E2E8F0" fillOpacity="0.45" stroke="#475569" strokeWidth="1.7" />
      <path
        d="M22 15.8C23.5 17.4 24.4 19.6 24.4 22C24.4 24.4 23.5 26.6 22 28.2C20.5 26.6 19.6 24.4 19.6 22C19.6 19.6 20.5 17.4 22 15.8Z"
        fill="#059669"
        fillOpacity="0.35"
      />
    </svg>
  )
}

export function TopicThumbnail({ topic, size = 32, className = '' }: TopicVisualProps) {
  const theme = getTopicTheme(topic)

  if (topic === 'NumPy') {
    return (
      <svg width={size} height={size} viewBox="0 0 32 32" fill="none" className={className} aria-hidden="true">
        <rect width="32" height="32" rx="8" fill={theme.bg} />
        <rect x="8" y="8" width="4" height="4" rx="1" fill={theme.color} />
        <rect x="14" y="8" width="4" height="4" rx="1" fill="#CBD5E1" />
        <rect x="20" y="8" width="4" height="4" rx="1" fill="#CBD5E1" />
        <rect x="8" y="14" width="4" height="4" rx="1" fill="#CBD5E1" />
        <rect x="14" y="14" width="4" height="4" rx="1" fill="#059669" />
        <rect x="20" y="14" width="4" height="4" rx="1" fill="#CBD5E1" />
        <rect x="8" y="20" width="4" height="4" rx="1" fill="#CBD5E1" />
        <rect x="14" y="20" width="4" height="4" rx="1" fill="#CBD5E1" />
        <rect x="20" y="20" width="4" height="4" rx="1" fill={theme.color} />
      </svg>
    )
  }

  if (topic === 'Linear algebra') {
    return (
      <svg width={size} height={size} viewBox="0 0 32 32" fill="none" className={className} aria-hidden="true">
        <rect width="32" height="32" rx="8" fill={theme.bg} />
        <path d="M9 23V9M9 23H23" stroke="#94A3B8" strokeWidth="1.5" strokeLinecap="round" />
        <path d="M9 23L21 11" stroke={theme.color} strokeWidth="1.9" strokeLinecap="round" />
        <path d="M16.5 11H21V15.5" stroke="#059669" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
    )
  }

  if (topic === 'Data preparation') {
    return (
      <svg width={size} height={size} viewBox="0 0 32 32" fill="none" className={className} aria-hidden="true">
        <rect width="32" height="32" rx="8" fill={theme.bg} />
        <path d="M8 10H24L18 17.2V23L14 21V17.2L8 10Z" stroke={theme.color} strokeWidth="1.75" strokeLinejoin="round" fill="#FFFFFF" />
      </svg>
    )
  }

  if (topic === 'Pandas') {
    return (
      <svg width={size} height={size} viewBox="0 0 32 32" fill="none" className={className} aria-hidden="true">
        <rect width="32" height="32" rx="8" fill={theme.bg} />
        <rect x="7" y="8" width="18" height="16" rx="2.5" fill="#FFFFFF" stroke="#0F172A" strokeWidth="1.6" />
        <line x1="7" y1="13" x2="25" y2="13" stroke="#0F172A" strokeWidth="1.5" />
        <line x1="13.5" y1="13" x2="13.5" y2="24" stroke="#CBD5E1" strokeWidth="1.4" />
        <line x1="7" y1="18.5" x2="25" y2="18.5" stroke="#CBD5E1" strokeWidth="1.4" />
      </svg>
    )
  }

  if (topic === 'SQL') {
    return (
      <svg width={size} height={size} viewBox="0 0 32 32" fill="none" className={className} aria-hidden="true">
        <rect width="32" height="32" rx="8" fill={theme.bg} />
        <ellipse cx="16" cy="11" rx="7.5" ry="3" fill="#FFFFFF" stroke="#0F172A" strokeWidth="1.6" />
        <path d="M8.5 11V21C8.5 22.66 11.86 24 16 24C20.14 24 23.5 22.66 23.5 21V11" stroke="#0F172A" strokeWidth="1.6" />
        <path d="M8.5 16C8.5 17.66 11.86 19 16 19C20.14 19 23.5 17.66 23.5 16" stroke="#94A3B8" strokeWidth="1.4" />
      </svg>
    )
  }

  if (topic === 'Statistics') {
    return (
      <svg width={size} height={size} viewBox="0 0 32 32" fill="none" className={className} aria-hidden="true">
        <rect width="32" height="32" rx="8" fill={theme.bg} />
        <path d="M6.5 22.5C10 22.5 12 10 16 10C20 10 22 22.5 25.5 22.5" stroke="#0F172A" strokeWidth="1.85" strokeLinecap="round" />
        <line x1="16" y1="10" x2="16" y2="23" stroke="#059669" strokeDasharray="2 2" strokeWidth="1.35" />
      </svg>
    )
  }

  if (topic === 'Metrics') {
    return (
      <svg width={size} height={size} viewBox="0 0 32 32" fill="none" className={className} aria-hidden="true">
        <rect width="32" height="32" rx="8" fill={theme.bg} />
        <rect x="8.5" y="8.5" width="6.5" height="6.5" rx="1.5" fill="#0F172A" />
        <rect x="17" y="8.5" width="6.5" height="6.5" rx="1.5" fill="#CBD5E1" />
        <rect x="8.5" y="17" width="6.5" height="6.5" rx="1.5" fill="#CBD5E1" />
        <rect x="17" y="17" width="6.5" height="6.5" rx="1.5" fill="#059669" />
      </svg>
    )
  }

  return (
    <svg width={size} height={size} viewBox="0 0 32 32" fill="none" className={className} aria-hidden="true">
      <rect width="32" height="32" rx="8" fill={theme.bg} />
      <circle cx="16" cy="9.5" r="2.25" fill="#0F172A" />
      <circle cx="10.5" cy="21.5" r="2.25" fill="#059669" />
      <circle cx="21.5" cy="21.5" r="2.25" fill="#475569" />
      <path d="M14.8 11.4L11.4 19.4M17.2 11.4L20.6 19.4" stroke="#0F172A" strokeWidth="1.6" strokeLinecap="round" />
    </svg>
  )
}
