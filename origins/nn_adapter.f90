! Keep the published read-only NN parameters resident between evaluations.
! Call pes_init exactly once per loaded library via the Python bridge.
subroutine pes(x,igrad,p,g,d)
  implicit none
  integer,intent(in)::igrad
  real(8),intent(in)::x(3,3)
  real(8),intent(out)::p,g(3,3),d(3,3)
  real(8)::tx(3,3),vpes(3),tg(9),tgn(9,3)
  tx=transpose(x)
  tg=0d0
  tgn=0d0
  call evvdvdx(tx,p,vpes,tg,tgn,igrad)
  g=transpose(reshape(tg,(/3,3/)))
  d=0d0
end subroutine
