export type TopicTheme = {
  color: string
  bg: string
  border: string
}

export function getTopicTheme(_topic: string): TopicTheme {
  return { color: '#334155', bg: '#f1f5f9', border: '#e2e8f0' }
}
