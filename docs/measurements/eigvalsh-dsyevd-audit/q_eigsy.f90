program q_eigsy
  implicit none
  integer, parameter :: qp = selected_real_kind(33, 4931)
  integer, parameter :: dp = selected_real_kind(15, 307)
  character(len=512) :: infile, outfile, nstr
  integer :: n, i, j, ierr
  real(dp), allocatable :: a_dp(:,:)
  real(qp), allocatable :: a(:,:), d(:), e(:), e2(:)

  call get_command_argument(1, infile)
  call get_command_argument(2, nstr)
  call get_command_argument(3, outfile)
  read(nstr, *) n

  allocate(a_dp(n, n), a(n, n), d(n), e(n), e2(n))
  open(unit=10, file=trim(infile), access='stream', form='unformatted', status='old')
  read(10) a_dp
  close(10)

  ! In C/Rust row-major `a_row[i*n + j]`, reading into Fortran column-major `a_dp(j, i)`
  ! means `a_dp(j, i) = a_row[i*n + j]`. Since `to_col` in linalg.rs transposes into
  ! `acol(i, j) = a_row[i*n + j]` and passes uplo='U' (`i <= j`), the upper triangle
  ! used by LAPACK is `a_row[i*n + j]` for `i <= j`, which is `a_dp(j, i)` for `i <= j`.
  do i = 1, n
    a(i, i) = real(a_dp(i, i), qp)
    do j = i + 1, n
      a(i, j) = real(a_dp(j, i), qp)
      a(j, i) = a(i, j)
    end do
  end do

  call tred1_qp(n, a, d, e, e2)
  call tql1_qp(n, d, e, ierr)
  if (ierr /= 0) then
    write(*,*) 'tql1_qp failed with ierr=', ierr
    stop 1
  end if

  open(unit=20, file=trim(outfile), status='replace', action='write')
  do i = 1, n
    write(20, '(ES46.34E4)') d(i)
  end do
  close(20)

contains

  subroutine tred1_qp(n, a, d, e, e2)
    integer, intent(in) :: n
    real(qp), intent(inout) :: a(n, n)
    real(qp), intent(out) :: d(n), e(n), e2(n)
    integer :: i, j, k, l, ii, jp1
    real(qp) :: f, g, h, scale

    do i = 1, n
      d(i) = a(n, i)
      a(n, i) = a(i, i)
    end do

    do ii = 1, n
      i = n + 1 - ii
      l = i - 1
      h = 0.0_qp
      scale = 0.0_qp
      if (l >= 1) then
        do k = 1, l
          scale = scale + abs(d(k))
        end do
        if (scale == 0.0_qp) then
          do j = 1, l
            d(j) = a(l, j)
            a(l, j) = a(i, j)
            a(i, j) = 0.0_qp
          end do
          e(i) = 0.0_qp
          e2(i) = 0.0_qp
          cycle
        end if
        do k = 1, l
          d(k) = d(k) / scale
          h = h + d(k) * d(k)
        end do
        e2(i) = scale * scale * h
        f = d(l)
        g = -sign(sqrt(h), f)
        e(i) = scale * g
        h = h - f * g
        d(l) = f - g
        if (l /= 1) then
          do j = 1, l
            e(j) = 0.0_qp
          end do
          do j = 1, l
            f = d(j)
            g = e(j) + a(j, j) * f
            jp1 = j + 1
            if (l >= jp1) then
              do k = jp1, l
                g = g + a(k, j) * d(k)
                e(k) = e(k) + a(k, j) * f
              end do
            end if
            e(j) = g
          end do
          f = 0.0_qp
          do j = 1, l
            e(j) = e(j) / h
            f = f + e(j) * d(j)
          end do
          h = f / (h + h)
          do j = 1, l
            e(j) = e(j) - h * d(j)
          end do
          do j = 1, l
            f = d(j)
            g = e(j)
            do k = j, l
              a(k, j) = a(k, j) - f * e(k) - g * d(k)
            end do
          end do
        end if
        do j = 1, l
          f = d(j)
          d(j) = a(l, j)
          a(l, j) = a(i, j)
          a(i, j) = f * scale
        end do
      else
        e(i) = 0.0_qp
        e2(i) = 0.0_qp
      end if
    end do
  end subroutine tred1_qp

  subroutine tql1_qp(n, d, e, ierr)
    integer, intent(in) :: n
    real(qp), intent(inout) :: d(n), e(n)
    integer, intent(out) :: ierr
    integer :: i, j, l, m, ii, l1, l2, mml
    real(qp) :: c, c2, c3, dl1, el1, f, g, h, p, r, s, s2, tst1, tst2

    ierr = 0
    if (n == 1) return
    do i = 2, n
      e(i - 1) = e(i)
    end do
    f = 0.0_qp
    tst1 = 0.0_qp
    e(n) = 0.0_qp

    do l = 1, n
      j = 0
      h = abs(d(l)) + abs(e(l))
      if (tst1 < h) tst1 = h
      do m = l, n
        tst2 = tst1 + abs(e(m))
        if (tst2 == tst1) exit
      end do
      if (m /= l) then
        do
          if (j == 100) then
            ierr = l
            return
          end if
          j = j + 1
          l1 = l + 1
          l2 = l1 + 1
          g = d(l)
          p = (d(l1) - g) / (2.0_qp * e(l))
          r = hypot(p, 1.0_qp)
          d(l) = e(l) / (p + sign(r, p))
          d(l1) = e(l) * (p + sign(r, p))
          dl1 = d(l1)
          h = g - d(l)
          if (l2 <= n) then
            do i = l2, n
              d(i) = d(i) - h
            end do
          end if
          f = f + h
          p = d(m)
          c = 1.0_qp
          c2 = c
          el1 = e(l1)
          s = 0.0_qp
          mml = m - l
          do ii = 1, mml
            c3 = c2
            c2 = c
            s2 = s
            i = m - ii
            g = c * e(i)
            h = c * p
            r = hypot(p, e(i))
            e(i + 1) = s * r
            s = e(i) / r
            c = p / r
            p = c * d(i) - s * g
            d(i + 1) = h + s * (c * g + s * d(i))
          end do
          p = -s * s2 * c3 * el1 * e(l) / dl1
          e(l) = s * p
          d(l) = c * p
          tst2 = tst1 + abs(e(l))
          if (tst2 <= tst1) exit
        end do
      end if
      p = d(l) + f
      i = l
      do while (i > 1)
        if (p >= d(i - 1)) exit
        d(i) = d(i - 1)
        i = i - 1
      end do
      d(i) = p
    end do
  end subroutine tql1_qp

end program q_eigsy
