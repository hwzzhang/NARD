subroutine nard_glassofast(n, s, penalty, tolerance, iterations, precision, covariance, info) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: n
  real(c_double), value :: tolerance
  integer(c_int), intent(inout) :: iterations
  integer(c_int), intent(out) :: info
  real(c_double), intent(in) :: s(n,n), penalty(n,n)
  real(c_double), intent(out) :: precision(n,n), covariance(n,n)
  real(c_double) :: diagonal(n), workspace(n)
  call glassofast(n, s, penalty, tolerance, iterations, 0, 0, &
                 precision, covariance, diagonal, workspace, info)
end subroutine nard_glassofast

subroutine nard_glassofast_warm(n, s, penalty, tolerance, iterations, precision, covariance, info, warm) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: n, warm
  real(c_double), value :: tolerance
  integer(c_int), intent(inout) :: iterations
  integer(c_int), intent(out) :: info
  real(c_double), intent(in) :: s(n,n), penalty(n,n)
  real(c_double), intent(inout) :: precision(n,n), covariance(n,n)
  real(c_double) :: diagonal(n), workspace(n)
  call glassofast(n, s, penalty, tolerance, iterations, 0, warm, &
                 precision, covariance, diagonal, workspace, info)
end subroutine nard_glassofast_warm
