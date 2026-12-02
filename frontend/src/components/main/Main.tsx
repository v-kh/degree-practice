import { useCallback, useEffect, useRef, useState } from 'react'
import type { ChangeEvent, FormEvent, ReactNode } from 'react'
import { api, ApiError } from '../../api'
import type { CurrentDataset, Dataset, DatasetDetails, Inventory, Prediction, TrainingJob } from '../../api'
import Icon from './Icon'
import './Main.css'

const navigation = [
  { id: 'overview', label: 'Обзор', icon: 'grid' },
  { id: 'datasets', label: 'Датасеты', icon: 'database' },
  { id: 'training', label: 'Обучение', icon: 'cpu' },
  { id: 'forecast', label: 'Прогноз', icon: 'chart' },
] as const

const initialInventory: Inventory = { datasets: [], active_model: null, latest_job: null }
const number = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 2 })
const date = new Intl.DateTimeFormat('ru-RU', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' })
const percent = new Intl.NumberFormat('ru-RU', { style: 'percent', maximumFractionDigits: 1 })
const levels = [
  { name: 'низкий', color: 'low' },
  { name: 'средний', color: 'medium' },
  { name: 'высокий', color: 'high' },
] as const
const methods: Record<string, string> = {
  average: 'Среднее',
  weighted_average: 'Взвешенное среднее',
  bagging: 'Бэггинг',
  median: 'Медиана',
  majority_vote: 'Голосование большинства',
  confidence_vote: 'Голосование с учётом уверенности',
  boosting: 'Бустинг',
}

// Показывает сообщение API, а при сбое связи предлагает повторить запрос.
function errorText(error: unknown) {
  return error instanceof ApiError ? error.message : 'Не удалось связаться с API. Проверьте подключение и повторите попытку.'
}

function productLabel(product: string) {
  if (product === 'conventional') return 'Обычный'
  if (product === 'organic') return 'Органический'
  return product
}

function options(values: string[]) {
  return [...new Set(values)].sort((first, second) => first.localeCompare(second, 'ru'))
}

// Загружает сведения о выбранном датасете и отменяет запрос при смене выбора или обновлении.
function useDataset(id: string, revision: number) {
  const [result, setResult] = useState<{ id: string; revision: number; details?: DatasetDetails; error?: string }>()
  useEffect(() => {
    if (!id) return
    const controller = new AbortController()
    api.dataset(id, controller.signal).then(
      (details) => { if (!controller.signal.aborted) setResult({ id, revision, details }) },
      (error: unknown) => { if (!controller.signal.aborted) setResult({ id, revision, error: errorText(error) }) },
    )
    return () => controller.abort()
  }, [id, revision])
  return result?.id === id && result.revision === revision ? result : undefined
}

function SelectField({ label, value, onChange, disabled, children }: {
  label: string
  value: string
  onChange: (value: string) => void
  disabled?: boolean
  children: ReactNode
}) {
  return (
    <label className="field">
      <span>{label}</span>
      <select disabled={disabled} value={value} onChange={(event) => onChange(event.currentTarget.value)}>
        {children}
      </select>
    </label>
  )
}

// Показывает состояние задачи и рассчитывает прогресс по числу обученных моделей.
function TrainingProgress({ job, name, error }: { job: TrainingJob | null; name?: string; error?: string }) {
  const progress = job?.total_models ? job.completed_models / job.total_models : 0
  const status = job ? { running: 'В процессе', succeeded: 'Завершено', failed: 'Ошибка' }[job.status] : 'Ожидание'
  return (
    <div className="training-progress">
      <div className="progress-heading">
        <h3>Статус обучения</h3>
        <span className={'pill progress-status ' + (job?.status ?? '')}><i />{status}</span>
      </div>
      {job ? (
        <>
          <progress max={job.total_models} value={job.completed_models} aria-label="Прогресс обучения" />
          <div className="progress-meta">
            <span>{job.completed_models} из {job.total_models} моделей</span>
            <strong>{percent.format(progress)}</strong>
          </div>
          <p className="job-context">
            {name ?? job.dataset_id}
            {job.region && ' · ' + job.region}
            {job.product_type && ' · ' + productLabel(job.product_type)}
          </p>
          {job.error && <p className="inline-error" role="alert">{job.error}</p>}
          {error && job.status === 'running' && <p className="inline-error" role="status">{error}</p>}
        </>
      ) : <p>Прогресс появится после запуска обучения.</p>}
    </div>
  )
}

// Показывает дату прогноза, данные серии и вероятности спроса по методам ансамбля.
function ForecastResults({ result }: { result: Prediction }) {
  return (
    <div className="forecast-results">
      <div className="forecast-facts">
        <div><span>Дата прогноза</span><strong>{date.format(new Date(result.forecast_date))}</strong></div>
        <div><span>Последний объём продаж</span><strong>{number.format(result.last_week_volume)}</strong></div>
        <div><span>Серия</span><strong>{result.region} / {productLabel(result.product_type)}</strong></div>
      </div>
      <div className="table-scroll">
        <table className="results-table">
          <thead>
            <tr><th scope="col">Метод</th><th scope="col">Уровень спроса</th><th scope="col">Вероятности по уровням</th></tr>
          </thead>
          <tbody>
            {Object.entries(result.predictions).map(([method, { demand_level, probabilities }]) => (
              <tr key={method}>
                <th scope="row">{methods[method] ?? method}</th>
                <td><span className={'pill demand ' + (levels.find((level) => level.name === demand_level)?.color ?? '')}>{demand_level}</span></td>
                <td>
                  <div className="probability-track" aria-hidden="true">
                    {levels.map(({ name, color }) => <i key={name} className={color} style={{ width: (probabilities[name] ?? 0) * 100 + '%' }} />)}
                  </div>
                  <div className="probability-labels">
                    {levels.map(({ name, color }) => <span key={name}><i className={color} />{name} {percent.format(probabilities[name] ?? 0)}</span>)}
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

// Открывает подтверждение удаления и предупреждает о сбросе активной модели.
function DeleteConfirmation({ target, busy, error, onCancel, onDelete }: {
  target: { dataset?: Dataset; count: number; clearsModel: boolean }
  busy: boolean
  error: string
  onCancel: () => void
  onDelete: () => void
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const dialog = ref.current
    if (dialog && !dialog.open) dialog.showModal()
  }, [])
  return (
    <dialog ref={ref} className="confirmation" aria-labelledby="delete-title"
      onCancel={(event) => { event.preventDefault(); if (!busy) onCancel() }}>
      <span className="confirmation-icon"><Icon name="trash" /></span>
      <h2 id="delete-title">{target.dataset ? 'Удалить датасет?' : 'Удалить все датасеты?'}</h2>
      <p>{target.dataset ? 'С сервера будет удалён файл «' + target.dataset.name + '».' : 'С сервера будут удалены все CSV-файлы датасетов (' + target.count + ').'}</p>
      {target.clearsModel && <p>Активная модель будет сброшена.</p>}
      {error && <p className="inline-error" role="alert">{error}</p>}
      <div className="dialog-actions">
        <button type="button" className="button secondary" disabled={busy} onClick={onCancel} autoFocus>Отмена</button>
        <button type="button" className="button danger" disabled={busy} onClick={onDelete}>{busy ? 'Удаляем…' : 'Удалить'}</button>
      </div>
    </dialog>
  )
}

// Собирает панель и хранит общее состояние датасетов, обучения и прогноза.
export default function Main() {
  const [section, setSection] = useState(window.location.hash.slice(1) || 'overview')
  const [inventory, setInventory] = useState(initialInventory)
  const [current, setCurrent] = useState<CurrentDataset | null>(null)
  const [connection, setConnection] = useState<'checking' | 'online' | 'offline'>('checking')
  const [refreshing, setRefreshing] = useState(true)
  const [detailsRevision, setDetailsRevision] = useState(0)
  const [loadError, setLoadError] = useState('')
  const [notice, setNotice] = useState<{ kind: 'success' | 'error'; text: string } | null>(null)
  const [selection, setSelection] = useState({ id: '', region: '', product: '' })
  const [forecastChoice, setForecastChoice] = useState({ region: '', product: '' })
  const [pollError, setPollError] = useState('')
  const [pending, setPending] = useState<'upload' | 'train' | 'predict' | 'delete' | null>(null)
  const [confirmation, setConfirmation] = useState<{ dataset?: Dataset; count: number; clearsModel: boolean } | null>(null)
  const [deleteError, setDeleteError] = useState('')
  const [prediction, setPrediction] = useState<{ jobId: string; result: Prediction } | null>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const refreshId = useRef(0)
  const latestAction = useRef(0)

  // Параллельно запрашивает состояние API, список и текущий датасет, отбрасывая устаревшие ответы.
  const refresh = useCallback(async (signal?: AbortSignal) => {
    const requestId = ++refreshId.current
    const actionId = latestAction.current
    const [health, datasets, latest] = await Promise.allSettled([api.health(signal), api.inventory(signal), api.current(signal)])
    if (signal?.aborted || requestId !== refreshId.current) return
    setConnection(health.status === 'fulfilled' && health.value ? 'online' : 'offline')
    setRefreshing(false)
    if (actionId !== latestAction.current) return
    if (datasets.status === 'fulfilled') setInventory(datasets.value)
    setCurrent(latest.status === 'fulfilled' ? latest.value : null)
    setLoadError(datasets.status === 'rejected' ? errorText(datasets.reason) : '')
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    const timer = window.setTimeout(() => void refresh(controller.signal), 0)
    const navigate = () => setSection(window.location.hash.slice(1) || 'overview')
    window.addEventListener('hashchange', navigate)
    return () => {
      window.clearTimeout(timer)
      controller.abort()
      window.removeEventListener('hashchange', navigate)
    }
  }, [refresh])

  const runningId = inventory.latest_job?.status === 'running' ? inventory.latest_job.id : undefined
  useEffect(() => {
    if (!runningId) return
    const controller = new AbortController()
    let timeout: number

    // Опрашивает статус задачи и обновляет данные панели после завершения обучения.
    async function poll(id: string) {
      try {
        const next = await api.job(id, controller.signal)
        if (controller.signal.aborted) return
        setPollError('')
        setInventory((previous) => previous.latest_job?.id === id ? { ...previous, latest_job: next } : previous)
        if (next.status !== 'running') {
          void refresh()
          return
        }
      } catch (error) {
        if (controller.signal.aborted) return
        setPollError('Статус временно недоступен. Повторяем запрос.')
        if (error instanceof ApiError && error.status === 404) void refresh()
      }
      timeout = window.setTimeout(() => void poll(id), 1500)
    }
    timeout = window.setTimeout(() => void poll(runningId), 900)
    return () => {
      controller.abort()
      window.clearTimeout(timeout)
    }
  }, [runningId, refresh])

  const { datasets, active_model: activeModel, latest_job: latestJob } = inventory
  const readyDatasets = datasets.filter((dataset) => dataset.summary !== null)
  const selectedId = readyDatasets.some((dataset) => dataset.dataset_id === selection.id)
    ? selection.id : readyDatasets[0]?.dataset_id ?? ''
  const details = useDataset(selectedId, detailsRevision)
  const activeId = activeModel?.dataset_id ?? ''
  const activeDetails = useDataset(activeId === selectedId ? '' : activeId, detailsRevision)
  const forecastDetails = activeId === selectedId ? details : activeDetails
  const trainable = details?.details?.series.filter((pair) => pair.can_train) ?? []
  const regions = options(trainable.map((pair) => pair.region))
  const region = regions.includes(selection.region) ? selection.region : ''
  const products = options(trainable.filter((pair) => !region || pair.region === region).map((pair) => pair.product_type))
  const product = products.includes(selection.product) ? selection.product : ''
  const forecastSeries = forecastDetails?.details?.series.filter((pair) =>
    (!activeModel?.region || pair.region === activeModel.region) &&
    (!activeModel?.product_type || pair.product_type === activeModel.product_type),
  ) ?? []
  const forecastRegions = options(forecastSeries.map((pair) => pair.region))
  const forecastRegion = forecastRegions.includes(forecastChoice.region) ? forecastChoice.region : forecastRegions[0] ?? ''
  const forecastProducts = options(forecastSeries.filter((pair) => pair.region === forecastRegion).map((pair) => pair.product_type))
  const forecastProduct = forecastProducts.includes(forecastChoice.product) ? forecastChoice.product : forecastProducts[0] ?? ''
  const forecastResult = prediction?.jobId === activeModel?.job_id ? prediction?.result : undefined
  const currentFile = datasets.find((dataset) => dataset.dataset_id === current?.dataset_id)
  const activeFile = datasets.find((dataset) => dataset.dataset_id === activeId)
  const jobFile = datasets.find((dataset) => dataset.dataset_id === latestJob?.dataset_id)
  const busy = pending !== null
  const canWrite = connection === 'online' && !busy

  // При выборе датасета сбрасывает регион и тип товара.
  function selectDataset(id: string) {
    setSelection({ id, region: '', product: '' })
  }

  function openTraining(id: string) {
    selectDataset(id)
    window.location.assign('#training')
  }

  // Готовит подтверждение и определяет, будет ли удален датасет активной модели.
  function requestDelete(dataset?: Dataset) {
    setDeleteError('')
    setConfirmation({ dataset, count: datasets.length, clearsModel: Boolean(activeId && (!dataset || activeId === dataset.dataset_id)) })
  }

  // Загружает выбранный CSV и подставляет его в форму обучения.
  async function upload(event: ChangeEvent<HTMLInputElement>) {
    const file = event.currentTarget.files?.[0]
    event.currentTarget.value = ''
    if (!file) return
    setPending('upload')
    setNotice(null)
    latestAction.current += 1
    try {
      const saved = await api.upload(file)
      selectDataset(saved.dataset_id)
      await refresh()
      setNotice({ kind: 'success', text: 'Загружен файл «' + saved.name + '».' })
    } catch (error) {
      setNotice({ kind: 'error', text: errorText(error) })
    } finally {
      setPending(null)
    }
  }

  // Удаляет подтвержденные файлы и очищает прогноз при сбросе активной модели.
  async function remove() {
    if (!confirmation) return
    setPending('delete')
    setDeleteError('')
    setNotice(null)
    latestAction.current += 1
    try {
      await api.remove(confirmation.dataset?.dataset_id ?? null)
      if (confirmation.clearsModel) setPrediction(null)
      await refresh()
      setConfirmation(null)
      setNotice({ kind: 'success', text: confirmation.dataset ? 'Датасет удалён.' : 'Все датасеты удалены.' })
    } catch (error) {
      setDeleteError(errorText(error))
      await refresh()
    } finally {
      setPending(null)
    }
  }

  // Запускает обучение с выбранными фильтрами и сохраняет задачу для опроса статуса.
  async function train(datasetId: string, chosenRegion?: string, chosenProduct?: string) {
    setPending('train')
    setNotice(null)
    setPollError('')
    latestAction.current += 1
    try {
      const job = await api.train({ dataset_id: datasetId, region: chosenRegion || null, product_type: chosenProduct || null })
      setInventory((previous) => ({ ...previous, latest_job: job }))
    } catch (error) {
      setNotice({ kind: 'error', text: errorText(error) })
      await refresh()
    } finally {
      setPending(null)
    }
  }

  // Запрашивает прогноз для выбранной серии и связывает результат с активной моделью.
  async function predict(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!activeModel || !forecastRegion || !forecastProduct) return
    setPending('predict')
    setNotice(null)
    setPrediction(null)
    try {
      setPrediction({ jobId: activeModel.job_id, result: await api.predict(forecastRegion, forecastProduct) })
    } catch (error) {
      setNotice({ kind: 'error', text: errorText(error) })
    } finally {
      setPending(null)
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#overview">
          <span className="brand-mark"><Icon name="mark" /></span>
          <span>Avo<span className="brand-accent">Forecast</span><small>Прогноз спроса</small></span>
        </a>
        <nav className="sidebar-nav" aria-label="Разделы панели">
          {navigation.map(({ id, label, icon }) => (
            <a key={id} href={'#' + id} aria-current={section === id ? 'location' : undefined}>
              <Icon name={icon} /><span>{label}</span>
            </a>
          ))}
        </nav>
        <div className="sidebar-footer">
          <Icon name="layers" /><span>Ансамбль нейросетей</span>
        </div>
      </aside>

      <div className="workspace">
        <header className="topbar">
          <div className="topbar-title"><Icon name="grid" /> <span>Рабочее пространство</span></div>
          <div className="topbar-actions">
            <span className={'connection ' + connection}><i />{connection === 'online' ? 'API подключён' : connection === 'offline' ? 'API недоступен' : 'Подключение…'}</span>
            <button className="icon-button refresh-button" type="button" aria-label="Обновить данные" title="Обновить данные" disabled={refreshing || busy}
              onClick={() => { setRefreshing(true); setDetailsRevision((revision) => revision + 1); void refresh() }}>
              <Icon name="refresh" className={refreshing ? 'spinning' : ''} />
            </button>
          </div>
        </header>

        <main className="dashboard" id="overview">
          <header className="page-heading">
            <div><h1>Панель прогнозирования</h1><p>Управляйте данными, обучайте модель и прогнозируйте спрос.</p></div>
            <button className="button primary upload-button" type="button" disabled={!canWrite} onClick={() => inputRef.current?.click()}>
              <Icon name="upload" />{pending === 'upload' ? 'Загрузка…' : 'Загрузить CSV'}
            </button>
            <input type="file" hidden accept=".csv,text/csv" ref={inputRef} onChange={(event) => void upload(event)} />
          </header>

          {loadError && <div className="notice error" role="alert"><Icon name="alert" />{loadError}</div>}
          {notice && (
            <div className={'notice floating-notice ' + notice.kind} role={notice.kind === 'error' ? 'alert' : 'status'}>
              <Icon name={notice.kind === 'error' ? 'alert' : 'check'} /><span>{notice.text}</span>
              <button type="button" className="icon-button" aria-label="Закрыть уведомление" onClick={() => setNotice(null)}><Icon name="close" /></button>
            </div>
          )}

          <section className="metrics" aria-label="Сводка">
            <article className="metric">
              <div className="metric-heading"><span className="metric-icon mint"><Icon name="database" /></span><h2>Датасеты</h2></div>
              <strong>{refreshing && !datasets.length ? '—' : number.format(datasets.length)}</strong><span>CSV-файлы на сервере</span>
            </article>
            <article className="metric">
              <div className="metric-heading"><span className="metric-icon sand"><Icon name="layers" /></span><h2>Строки данных</h2></div>
              <strong>{current ? number.format(current.summary.row_count) : '—'}</strong><span title={currentFile?.name}>{currentFile?.name ?? 'Актуальный датасет'}</span>
            </article>
            <article className="metric">
              <div className="metric-heading"><span className="metric-icon sage"><Icon name="cpu" /></span><h2>Модель</h2></div>
              <strong>{runningId ? 'Обучение' : activeModel ? 'Готова' : 'Ожидает'}</strong><span title={activeFile?.name}>{activeFile?.name ?? 'Активная модель'}</span>
            </article>
          </section>

          <div className="work-grid">
            <section className="panel datasets-panel" id="datasets" aria-labelledby="datasets-title">
              <header className="panel-heading">
                <div><h2 id="datasets-title">Датасеты</h2><p>Файлы, доступные на сервере</p></div>
                <button className="button text-button" type="button" disabled={!canWrite || Boolean(runningId) || !datasets.length} onClick={() => requestDelete()}>
                  <Icon name="trash" /> <span>Удалить все</span>
                </button>
              </header>
              {datasets.length ? (
                <div className="table-scroll">
                  <table className="dataset-table">
                    <thead><tr><th scope="col">Файл</th><th scope="col">Строки</th><th scope="col">Статус</th><th scope="col">Действия</th></tr></thead>
                    <tbody>
                      {datasets.map((dataset) => (
                        <tr key={dataset.dataset_id}>
                          <th scope="row">
                            <button type="button" className="file-button" disabled={!dataset.summary} onClick={() => openTraining(dataset.dataset_id)}>
                              <span className="file-icon"><Icon name="file" /></span>
                              <span className="file-text"><strong title={dataset.name}>{dataset.name}</strong><small>{date.format(new Date(dataset.modified_at))}</small></span>
                            </button>
                          </th>
                          <td>{dataset.summary ? number.format(dataset.summary.row_count) : '—'}</td>
                          <td>
                            {dataset.error ? <span className="pill failed" title={dataset.error}>Ошибка CSV</span>
                              : activeId === dataset.dataset_id ? <span className="pill active"><i />Модель</span>
                              : current?.dataset_id === dataset.dataset_id ? <span className="pill active"><i />Актуальный</span>
                              : <span className="pill">Загружен</span>}
                          </td>
                          <td>
                            <div className="row-actions">
                              <button type="button" className="button row-train" aria-label={'Обучить на файле ' + dataset.name} title="Обучить на всём датасете" disabled={!canWrite || Boolean(runningId) || !dataset.summary}
                                onClick={() => { openTraining(dataset.dataset_id); void train(dataset.dataset_id) }}><Icon name="play" /><span>Обучить</span></button>
                              <button type="button" className="icon-button row-delete" aria-label={'Удалить ' + dataset.name} title={'Удалить ' + dataset.name}
                                disabled={!canWrite || Boolean(runningId)} onClick={() => requestDelete(dataset)}><Icon name="trash" /></button>
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="empty-state dataset-empty">
                  <span className="empty-icon"><Icon name="database" /></span>
                  <strong>{refreshing ? 'Загружаем список…' : loadError ? 'Список недоступен' : 'На сервере пока нет датасетов'}</strong>
                  {!refreshing && !loadError && <p>Загрузите CSV, чтобы начать обучение.</p>}
                </div>
              )}
              {details?.details && (
                <dl className="dataset-details" aria-label={'Сводка по файлу ' + details.details.name}>
                  <div><dt>Столбцы</dt><dd>{number.format(details.details.summary.column_count)}</dd></div>
                  <div><dt>Заполненные ячейки</dt><dd>{number.format(details.details.summary.filled_cell_count)}</dd></div>
                  <div><dt>Пустые ячейки</dt><dd>{number.format(details.details.summary.empty_cell_count)}</dd></div>
                  <div><dt>Серии</dt><dd>{number.format(details.details.series.length)}</dd></div>
                </dl>
              )}
            </section>

            <section className="panel training-panel" id="training" aria-labelledby="training-title">
              <header className="panel-heading">
                <div><h2 id="training-title">Обучение</h2><p>Выберите данные для модели</p></div>
                <span className="section-icon"><Icon name="cpu" /></span>
              </header>
              <form className="training-form" onSubmit={(event) => { event.preventDefault(); void train(selectedId, region, product) }}>
                <SelectField label="Датасет" value={selectedId} onChange={selectDataset} disabled={!readyDatasets.length || Boolean(runningId) || busy}>
                  {!readyDatasets.length && <option value="">Выберите датасет</option>}
                  {readyDatasets.map((dataset) => <option key={dataset.dataset_id} value={dataset.dataset_id}>{dataset.name}</option>)}
                </SelectField>
                <div className="field-row">
                  <SelectField label="Регион" value={region} disabled={!regions.length || Boolean(runningId) || busy}
                    onChange={(value) => setSelection({ id: selectedId, region: value, product: '' })}>
                    <option value="">Все регионы</option>
                    {regions.map((value) => <option key={value}>{value}</option>)}
                  </SelectField>
                  <SelectField label="Тип товара" value={product} disabled={!products.length || Boolean(runningId) || busy}
                    onChange={(value) => setSelection({ id: selectedId, region, product: value })}>
                    <option value="">Все типы</option>
                    {products.map((value) => <option key={value} value={value}>{productLabel(value)}</option>)}
                  </SelectField>
                </div>
                {details?.error && <p className="inline-error" role="alert">{details.error}</p>}
                {details?.details && !trainable.length && <p className="inline-error">Для обучения нужны хотя бы две недели подряд в одной серии.</p>}
                <button className="button primary train-button" type="submit" disabled={!canWrite || Boolean(runningId) || !trainable.length}>
                  <Icon name="play" />{pending === 'train' ? 'Запускаем…' : 'Начать обучение'}
                </button>
              </form>
              <TrainingProgress job={latestJob} name={jobFile?.name} error={pollError} />
            </section>
          </div>

          <section className="panel forecast-panel" id="forecast" aria-labelledby="forecast-title">
            <header className="panel-heading">
              <div><h2 id="forecast-title">Прогноз спроса</h2><p>{activeFile ? 'Модель обучена на файле ' + activeFile.name : 'Сравните результаты семи методов ансамбля'}</p></div>
              <span className="section-icon"><Icon name="chart" /></span>
            </header>
            <form className="forecast-form" onSubmit={(event) => void predict(event)}>
              <SelectField label="Регион" value={forecastRegion} disabled={!forecastRegions.length || busy || Boolean(runningId)}
                onChange={(value) => setForecastChoice({ region: value, product: '' })}>
                {!forecastRegions.length && <option value="">Выберите регион</option>}
                {forecastRegions.map((value) => <option key={value}>{value}</option>)}
              </SelectField>
              <SelectField label="Тип товара" value={forecastProduct} disabled={!forecastProducts.length || busy || Boolean(runningId)}
                onChange={(value) => setForecastChoice({ region: forecastRegion, product: value })}>
                {!forecastProducts.length && <option value="">Выберите тип товара</option>}
                {forecastProducts.map((value) => <option key={value} value={value}>{productLabel(value)}</option>)}
              </SelectField>
              <button className="button secondary forecast-button" type="submit" disabled={!canWrite || Boolean(runningId) || !forecastRegion || !forecastProduct}>
                <Icon name="pulse" />{pending === 'predict' ? 'Считаем…' : 'Получить прогноз'}
              </button>
            </form>
            {forecastDetails?.error && <p className="forecast-error inline-error" role="alert">{forecastDetails.error}</p>}
            {forecastResult ? <ForecastResults result={forecastResult} /> : (
              <div className="empty-state forecast-empty">
                <span className="empty-icon"><Icon name="chart" /></span>
                <div>
                  <strong>Результаты прогноза появятся здесь</strong>
                  <p>{runningId ? 'Дождитесь завершения обучения.' : activeModel ? 'Выберите серию и получите прогноз на следующую неделю после последней записи.' : 'Обучите модель, чтобы выбрать серию и получить прогноз.'}</p>
                </div>
              </div>
            )}
          </section>
        </main>
      </div>
      {confirmation && <DeleteConfirmation target={confirmation} busy={pending === 'delete'} error={deleteError}
        onCancel={() => setConfirmation(null)} onDelete={() => void remove()} />}
    </div>
  )
}
