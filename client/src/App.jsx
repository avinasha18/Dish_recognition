import { useEffect, useMemo, useState } from 'react'

const API_URL = 'http://localhost:8001/analyze-meal'

function App() {
  
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const nutrition = result?.nutrition ?? null
  const guidance = result?.health_guidance ?? null
  const disclaimer = result?.disclaimer ?? ''
  const predictedFoods = result?.predicted_foods ?? []
  const basis = nutrition?.basis ?? 'per_100g'

  const macroItems = useMemo(() => {
    if (!nutrition) {
      return []
    }
    return [
      { label: 'Carbs', value: nutrition.carbs, color: 'bg-sky-500' },
      { label: 'Protein', value: nutrition.protein, color: 'bg-emerald-500' },
      { label: 'Fat', value: nutrition.fat, color: 'bg-amber-500' },
      { label: 'Fiber', value: nutrition.fiber, color: 'bg-violet-500' },
    ]
  }, [nutrition])

  const handleFileChange = (event) => {
    const selected = event.target.files?.[0] ?? null
    setFile(selected)
    setResult(null)
    setError('')
    if (selected) {
      const url = URL.createObjectURL(selected)
      setPreviewUrl(url)
    } else {
      setPreviewUrl('')
    }
  }

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl)
      }
    }
  }, [previewUrl])

  const handleSubmit = async (event) => {
    event.preventDefault()
    if (!file) {
      setError('Please upload an image to continue.')
      return
    }
    setLoading(true)
    setError('')
    setResult(null)

    try {
      const formData = new FormData()
      formData.append('file', file)

      const response = await fetch(API_URL, {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        const payload = await response.json().catch(() => ({}))
        const message = payload?.detail || 'Prediction failed. Please try again.'
        throw new Error(message)
      }

      const data = await response.json()
      setResult(data)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Something went wrong.')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <div className="mx-auto flex w-full max-w-5xl flex-col gap-8 px-4 py-10">
        <header className="text-center">
          <h1 className="text-3xl font-semibold sm:text-4xl">Dietary Advisory</h1>
          <p className="mt-2 text-sm text-slate-600 sm:text-base">
            Upload a food image to receive a nutrition estimate and health guidance.
          </p>
        </header>

        <div className="grid gap-6 lg:grid-cols-[1.1fr_0.9fr]">
          <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <h2 className="text-lg font-semibold">Upload Image</h2>
            <p className="mt-1 text-sm text-slate-500">
              JPEG or PNG formats work best.
            </p>

            <form className="mt-5 space-y-4" onSubmit={handleSubmit}>
              <label className="flex cursor-pointer flex-col items-center gap-3 rounded-xl border border-dashed border-slate-300 bg-slate-50 p-6 text-center">
                <input
                  type="file"
                  accept="image/*"
                  onChange={handleFileChange}
                  className="hidden"
                />
                <span className="text-sm font-medium text-slate-700">
                  {file ? file.name : 'Click to select an image'}
                </span>
                <span className="text-xs text-slate-500">
                  Max size depends on your backend configuration.
                </span>
              </label>

              {previewUrl && (
                <div className="overflow-hidden rounded-xl border border-slate-200">
                  <img
                    src={previewUrl}
                    alt="Preview"
                    className="h-64 w-full object-cover"
                  />
                </div>
              )}

              <button
                type="submit"
                disabled={loading}
                className="w-full rounded-xl bg-slate-900 px-4 py-2 text-sm font-semibold text-white transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:bg-slate-400"
              >
              {loading ? 'Analyzing...' : 'Analyze Meal'}
              </button>
            </form>

            {error && (
              <div className="mt-4 rounded-xl border border-red-200 bg-red-50 p-3 text-sm text-red-700">
                {error}
              </div>
            )}
          </section>

          <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <h2 className="text-lg font-semibold">Prediction</h2>
            {!result && !loading && (
              <p className="mt-3 text-sm text-slate-500">
                Upload an image to see predictions.
              </p>
            )}

            {loading && (
              <div className="mt-4 rounded-xl border border-slate-200 bg-slate-50 p-4 text-sm text-slate-600">
                Running inference on the server. This may take a few seconds.
              </div>
            )}

            {result && (
              <div className="mt-4 space-y-4">
                {predictedFoods.length > 0 && (
                  <div className="rounded-xl border border-slate-200 bg-slate-50 p-4">
                    <p className="text-xs uppercase tracking-wide text-slate-500">
                      Predicted food (from model)
                    </p>
                    <p className="mt-1 text-lg font-semibold text-slate-900">
                      {predictedFoods[0].replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase())}
                    </p>
                    {predictedFoods.length > 1 && (
                      <p className="mt-1 text-sm text-slate-600">
                        Also likely: {predictedFoods.slice(1).map((f) => f.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase())).join(', ')}
                      </p>
                    )}
                  </div>
                )}
                <div className="rounded-xl border border-slate-200 bg-white p-4">
                  <div className="flex items-center justify-between">
                    <p className="text-sm font-semibold">Estimated Nutrition</p>
                    <span className="text-xs text-slate-500">{basis.replace('_', ' ')}</span>
                  </div>
                  {nutrition ? (
                    <div className="mt-3 space-y-3">
                      <div className="rounded-lg bg-slate-50 px-3 py-2">
                        <p className="text-xs uppercase tracking-wide text-slate-500">
                          Calories
                        </p>
                        <p className="text-2xl font-semibold text-slate-900">
                          {nutrition.calories?.toFixed(2) ?? 'N/A'}
                        </p>
                      </div>
                      <div className="grid gap-3 sm:grid-cols-2">
                        {macroItems.map((item) => (
                          <div key={item.label} className="space-y-1">
                            <div className="flex items-center justify-between text-xs font-medium text-slate-600">
                              <span>{item.label}</span>
                              <span>{item.value ?? 'N/A'}</span>
                            </div>
                            <div className="h-2 w-full rounded-full bg-slate-100">
                              <div
                                className={`h-2 rounded-full ${item.color}`}
                                style={{
                                  width:
                                    typeof item.value === 'number'
                                      ? `${Math.min(item.value, 100)}%`
                                      : '0%',
                                }}
                              />
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  ) : (
                    <p className="mt-3 text-sm text-slate-500">
                      Nutrition estimate unavailable for this input.
                    </p>
                  )}
                  {disclaimer && (
                    <p className="mt-3 text-xs text-slate-500">{disclaimer}</p>
                  )}
                </div>

                {/* Health guidance commented out for now
                {guidance && (
                  <div className="rounded-xl border border-slate-200 bg-white p-4">
                    <p className="text-sm font-semibold">Health Guidance</p>
                    <div className="mt-3 space-y-3 text-sm text-slate-700">
                      <div className="rounded-lg bg-slate-50 px-3 py-2">
                        <p className="text-xs uppercase tracking-wide text-slate-500">
                          Portion Guidance
                        </p>
                        <p className="mt-1 font-medium">{guidance.portion_guidance}</p>
                      </div>
                      <div className="rounded-lg bg-slate-50 px-3 py-2">
                        <p className="text-xs uppercase tracking-wide text-slate-500">
                          Timing Advice
                        </p>
                        <p className="mt-1 font-medium">{guidance.timing_advice}</p>
                      </div>
                      <div className="grid gap-3 sm:grid-cols-2">
                        <div>
                          <p className="text-xs uppercase tracking-wide text-slate-500">
                            Recommended For
                          </p>
                          <ul className="mt-2 list-inside list-disc space-y-1">
                            {guidance.recommended_for.map((item) => (
                              <li key={item}>{item}</li>
                            ))}
                          </ul>
                        </div>
                        <div>
                          <p className="text-xs uppercase tracking-wide text-slate-500">
                            Limit / Avoid
                          </p>
                          <ul className="mt-2 list-inside list-disc space-y-1">
                            {guidance.limit_for.map((item) => (
                              <li key={`limit-${item}`}>Limit: {item}</li>
                            ))}
                            {guidance.avoid_for.map((item) => (
                              <li key={`avoid-${item}`}>Avoid: {item}</li>
                            ))}
                          </ul>
                        </div>
                      </div>
                      {guidance.advice.length > 0 && (
                        <div>
                          <p className="text-xs uppercase tracking-wide text-slate-500">Advice</p>
                          <ul className="mt-2 list-inside list-disc space-y-1">
                            {guidance.advice.map((item) => (
                              <li key={item}>{item}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                      {guidance.suggestions.length > 0 && (
                        <div>
                          <p className="text-xs uppercase tracking-wide text-slate-500">
                            Smart Suggestions
                          </p>
                          <ul className="mt-2 list-inside list-disc space-y-1">
                            {guidance.suggestions.map((item) => (
                              <li key={item}>{item}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </div>
                  </div>
                )}
                */}
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  )
}

export default App
