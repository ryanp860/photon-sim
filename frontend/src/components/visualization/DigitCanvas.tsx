import {
  MouseEvent,
  TouchEvent,
  useCallback,
  useEffect,
  useImperativeHandle,
  useRef,
  forwardRef,
  useState,
} from 'react'

export interface DigitCanvasHandle {
  clear: () => void
  getPixels: () => number[] // 784-length, 0..1
  setFromPixels: (pixels: number[]) => void
}

interface Props {
  size?: number
  brushSize?: number
  onChange?: (pixels: number[]) => void
}

const CELL = 28

const DigitCanvas = forwardRef<DigitCanvasHandle, Props>(function DigitCanvas(
  { size = 280, brushSize = 18, onChange },
  ref,
) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [drawing, setDrawing] = useState(false)

  const getCtx = useCallback(() => {
    const c = canvasRef.current
    if (!c) return null
    return c.getContext('2d')
  }, [])

  const emit = useCallback(() => {
    if (!onChange) return
    const pixels = serialize()
    onChange(pixels)
  }, [onChange])

  const clear = useCallback(() => {
    const ctx = getCtx()
    if (!ctx || !canvasRef.current) return
    ctx.fillStyle = '#000'
    ctx.fillRect(0, 0, canvasRef.current.width, canvasRef.current.height)
    emit()
  }, [getCtx, emit])

  const serialize = useCallback((): number[] => {
    const c = canvasRef.current
    if (!c) return new Array(784).fill(0)
    const off = document.createElement('canvas')
    off.width = CELL
    off.height = CELL
    const octx = off.getContext('2d')!
    octx.drawImage(c, 0, 0, CELL, CELL)
    const data = octx.getImageData(0, 0, CELL, CELL).data
    const out = new Array(784).fill(0)
    for (let i = 0; i < 784; i++) {
      // mean of RGB as grayscale; we inverted the scheme: white strokes on black
      const r = data[i * 4]
      const g = data[i * 4 + 1]
      const b = data[i * 4 + 2]
      out[i] = (r + g + b) / (3 * 255)
    }
    return out
  }, [])

  const setFromPixels = useCallback(
    (pixels: number[]) => {
      const c = canvasRef.current
      if (!c || pixels.length !== 784) return
      const ctx = c.getContext('2d')!
      const off = document.createElement('canvas')
      off.width = CELL
      off.height = CELL
      const octx = off.getContext('2d')!
      const img = octx.createImageData(CELL, CELL)
      for (let i = 0; i < 784; i++) {
        const v = Math.max(0, Math.min(1, pixels[i])) * 255
        img.data[i * 4] = v
        img.data[i * 4 + 1] = v
        img.data[i * 4 + 2] = v
        img.data[i * 4 + 3] = 255
      }
      octx.putImageData(img, 0, 0)
      ctx.imageSmoothingEnabled = false
      ctx.fillStyle = '#000'
      ctx.fillRect(0, 0, c.width, c.height)
      ctx.drawImage(off, 0, 0, c.width, c.height)
      ctx.imageSmoothingEnabled = true
      emit()
    },
    [emit],
  )

  useImperativeHandle(ref, () => ({ clear, getPixels: serialize, setFromPixels }), [
    clear,
    serialize,
    setFromPixels,
  ])

  useEffect(() => {
    clear()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const canvasCoords = (e: MouseEvent | TouchEvent): { x: number; y: number } | null => {
    const c = canvasRef.current
    if (!c) return null
    const rect = c.getBoundingClientRect()
    const clientX =
      'touches' in e ? e.touches[0]?.clientX ?? (e as any).changedTouches?.[0]?.clientX : e.clientX
    const clientY =
      'touches' in e ? e.touches[0]?.clientY ?? (e as any).changedTouches?.[0]?.clientY : e.clientY
    if (clientX == null || clientY == null) return null
    return {
      x: ((clientX - rect.left) / rect.width) * c.width,
      y: ((clientY - rect.top) / rect.height) * c.height,
    }
  }

  const start = (e: MouseEvent | TouchEvent) => {
    const pt = canvasCoords(e)
    if (!pt) return
    const ctx = getCtx()
    if (!ctx) return
    setDrawing(true)
    ctx.beginPath()
    ctx.moveTo(pt.x, pt.y)
    ctx.strokeStyle = '#fff'
    ctx.lineWidth = brushSize
    ctx.lineCap = 'round'
    ctx.lineJoin = 'round'
    ctx.lineTo(pt.x + 0.01, pt.y + 0.01)
    ctx.stroke()
  }

  const move = (e: MouseEvent | TouchEvent) => {
    if (!drawing) return
    const pt = canvasCoords(e)
    if (!pt) return
    const ctx = getCtx()
    if (!ctx) return
    ctx.lineTo(pt.x, pt.y)
    ctx.stroke()
  }

  const end = () => {
    if (!drawing) return
    setDrawing(false)
    emit()
  }

  return (
    <canvas
      ref={canvasRef}
      role="img"
      aria-label="Digit to classify; draw with a mouse or finger"
      width={size}
      height={size}
      className="rounded-lg border border-surface-border bg-black touch-none cursor-crosshair"
      style={{ width: size, height: size }}
      onMouseDown={start}
      onMouseMove={move}
      onMouseUp={end}
      onMouseLeave={end}
      onTouchStart={(e) => {
        e.preventDefault()
        start(e)
      }}
      onTouchMove={(e) => {
        e.preventDefault()
        move(e)
      }}
      onTouchEnd={end}
    />
  )
})

export default DigitCanvas
