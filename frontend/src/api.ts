export interface DatasetSummary {
  row_count: number
  column_count: number
  filled_cell_count: number
  empty_cell_count: number
}

export interface Dataset {
  dataset_id: string
  name: string
  modified_at: string
  summary: DatasetSummary | null
  error?: string
}

export interface Series {
  region: string
  product_type: string
  can_train: boolean
}

export interface DatasetDetails extends Dataset {
  summary: DatasetSummary
  series: Series[]
}

interface TrainingSelection {
  dataset_id: string
  region: string | null
  product_type: string | null
}

export interface TrainingJob extends TrainingSelection {
  id: string
  status: 'running' | 'succeeded' | 'failed'
  error: string | null
  completed_models: number
  total_models: number
}

export interface ActiveModel extends TrainingSelection {
  job_id: string
}

export interface Inventory {
  datasets: Dataset[]
  active_model: ActiveModel | null
  latest_job: TrainingJob | null
}

export interface CurrentDataset {
  dataset_id: string
  summary: DatasetSummary
  active_model_dataset_id: string | null
}

export interface Prediction {
  dataset_id: string
  region: string
  product_type: string
  forecast_date: string
  last_week_volume: number
  predictions: Record<string, { demand_level: string; probabilities: Record<string, number> }>
}

export class ApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.status = status
  }
}

async function json<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, { cache: 'no-store', ...options })
  const body = await response.json().catch(() => null)
  if (!response.ok || body === null) {
    throw new ApiError(body?.error || 'Сервер вернул ошибку. Проверьте, запущен ли Django.', response.status)
  }
  return body
}

const datasetPath = (id: string) => '/api/datasets/' + encodeURIComponent(id) + '/'

export const api = {
  async health(signal?: AbortSignal) {
    const response = await fetch('/hello', { signal, cache: 'no-store' })
    return response.ok && (await response.text()).trim() === 'Hello world!'
  },
  inventory: (signal?: AbortSignal) => json<Inventory>('/api/datasets/', { signal }),
  async current(signal?: AbortSignal) {
    try {
      return await json<CurrentDataset>('/api/datasets/current/', { signal })
    } catch (error) {
      if (error instanceof ApiError && error.status === 404) return null
      throw error
    }
  },
  dataset: (id: string, signal?: AbortSignal) => json<DatasetDetails>(datasetPath(id), { signal }),
  upload(file: File) {
    const form = new FormData()
    form.append('file', file)
    return json<DatasetDetails>('/api/datasets/save/', { method: 'POST', body: form })
  },
  remove(id: string | null) {
    return json<{ deleted_files: number }>(id ? datasetPath(id) : '/api/datasets/delete', { method: 'DELETE' })
  },
  train(selection: TrainingSelection) {
    return json<TrainingJob>('/api/training/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(selection),
    })
  },
  job: (id: string, signal: AbortSignal) => json<TrainingJob>('/api/training/' + encodeURIComponent(id) + '/', { signal }),
  predict(region: string, productType: string) {
    const parameters = new URLSearchParams({ region, product_type: productType })
    return json<Prediction>('/api/predictions/?' + parameters.toString())
  },
}
