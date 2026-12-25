import { ChevronLeft, ChevronRight } from 'lucide-react'
import { useState, type FormEvent } from 'react'

type PaginationProps = {
  currentPage: number
  totalItems: number
  pageSize: number
  onPageChange: (page: number) => void
  onPageSizeChange: (size: number) => void
}

function buildPageNumbers(current: number, total: number): Array<number | 'ellipsis-left' | 'ellipsis-right'> {
  if (total <= 7) {
    return Array.from({ length: total }, (_, idx) => idx + 1)
  }
  const items: Array<number | 'ellipsis-left' | 'ellipsis-right'> = [1]
  const start = Math.max(2, current - 1)
  const end = Math.min(total - 1, current + 1)

  if (start > 2) items.push('ellipsis-left')
  for (let p = start; p <= end; p += 1) items.push(p)
  if (end < total - 1) items.push('ellipsis-right')
  items.push(total)
  return items
}

export function Pagination({
  currentPage,
  totalItems,
  pageSize,
  onPageChange,
  onPageSizeChange,
}: PaginationProps) {
  const [jumpInput, setJumpInput] = useState('')
  const totalPages = Math.max(1, Math.ceil(totalItems / pageSize))
  const safePage = Math.min(Math.max(1, currentPage), totalPages)
  const startIndex = totalItems === 0 ? 0 : (safePage - 1) * pageSize + 1
  const endIndex = Math.min(totalItems, safePage * pageSize)
  const pageNumbers = buildPageNumbers(safePage, totalPages)

  const handleJump = (event: FormEvent) => {
    event.preventDefault()
    const num = Number(jumpInput.trim())
    if (!Number.isInteger(num) || num < 1 || num > totalPages) return
    onPageChange(num)
    setJumpInput('')
  }

  return (
    <div className="pagination-bar" role="navigation" aria-label="Problem bank pagination">
      <div className="pagination-summary">
        <span className="mono-num">
          Showing <strong>{startIndex}–{endIndex}</strong> of <strong>{totalItems}</strong>
        </span>

        <label className="page-size-label">
          <span>Per page</span>
          <select
            className="page-size-select"
            value={pageSize}
            onChange={(e) => onPageSizeChange(Number(e.target.value))}
            aria-label="Problems per page"
          >
            <option value={12}>12</option>
            <option value={24}>24</option>
            <option value={48}>48</option>
          </select>
        </label>
      </div>

      <div className="pagination-controls">
        <button
          type="button"
          className="page-nav-btn"
          disabled={safePage <= 1}
          onClick={() => onPageChange(safePage - 1)}
          title="Previous page (P)"
        >
          <ChevronLeft size={14} strokeWidth={2} aria-hidden="true" />
          <span>Prev</span>
        </button>

        <div className="page-numbers">
          {pageNumbers.map((item) =>
            typeof item === 'number' ? (
              <button
                key={item}
                type="button"
                className={`page-num-btn mono-num ${item === safePage ? 'is-current' : ''}`}
                aria-current={item === safePage ? 'page' : undefined}
                onClick={() => onPageChange(item)}
              >
                {item}
              </button>
            ) : (
              <span key={item} className="page-ellipsis" aria-hidden="true">
                &hellip;
              </span>
            ),
          )}
        </div>

        <button
          type="button"
          className="page-nav-btn"
          disabled={safePage >= totalPages}
          onClick={() => onPageChange(safePage + 1)}
          title="Next page (N)"
        >
          <span>Next</span>
          <ChevronRight size={14} strokeWidth={2} aria-hidden="true" />
        </button>

        <form className="page-jump-form" onSubmit={handleJump}>
          <input
            type="number"
            min={1}
            max={totalPages}
            value={jumpInput}
            onChange={(e) => setJumpInput(e.target.value)}
            placeholder={`1–${totalPages}`}
            className="page-jump-input mono-num"
            aria-label="Jump to page number"
          />
          <button type="submit" className="page-jump-btn">
            Go
          </button>
        </form>
      </div>
    </div>
  )
}
