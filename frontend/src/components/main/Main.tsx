import { useState } from 'react'
import './Main.css'

function Main() {
  const [data, setData] = useState('')
  const [error, setError] = useState('')
  const [isLoading, setIsLoading] = useState(false)

  async function getData() {
    setIsLoading(true)
    setData('')
    setError('')

    try {
      const response = await fetch('/hello', { method: 'GET' })
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`)
      }
      setData(await response.text())
    } catch (error) {
      setError(`Не удалось получить данные: ${error instanceof Error ? error.message : 'ошибка запроса'}`)
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <main className="main">
      <button
        type="button"
        className="get-data"
        onClick={getData}
        disabled={isLoading}
        aria-busy={isLoading}
      >
        GetData
      </button>
      <div className="result" aria-live="polite">
        {isLoading ? 'Загрузка…' : error || data}
      </div>
    </main>
  )
}

export default Main

