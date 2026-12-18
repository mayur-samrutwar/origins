! Origins propagation on a single adiabatic potential. Atomic order OON or ONN.
! Double precision. Variables in angstrom, fs, eV and unified atomic mass units.
subroutine integrate(x0,v0,mass,conv,dt,steps,stop_out,coords,vel,ener,used) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: steps,stop_out
  integer(c_int), intent(out) :: used
  real(c_double),value::conv,dt
  real(c_double),intent(in)::x0(3,3),v0(3,3),mass(3)
  real(c_double),intent(out)::coords(3,3,0:steps),vel(3,3,0:steps),ener(2,0:steps)
  real(c_double)::x(3,3),v(3,3),g(3,3),d(3,3),e(1),inv(3),dx(3),dv(3),dr(3)
  integer :: k,i,j,a,b
  logical :: separated
  x=x0
  v=v0
  inv=.5d0*dt*conv/mass
  do k=0,steps
    call pes(x,1,e,g,d)
    if(k>0)then
      do i=1,3
        v(i,:)=v(i,:)-inv(i)*g(i,:)
      end do
    end if
    coords(:,:,k)=x
    vel(:,:,k)=v
    ener(1,k)=e(1)
    ener(2,k)=.5d0*dot_product(mass,sum(v*v,dim=2))/conv
    used=k
    if(.not.(abs(ener(1,k))+abs(ener(2,k))<200.d0)) return
    if(k>0 .and. stop_out==1)then
      ! Label-blind exit, test every atom as possible isolated spectator.
      separated=.false.
      do j=1,3
        a=mod(j,3)+1
        b=mod(j+1,3)+1
        dr=x(a,:)-x(b,:)
        if(dot_product(dr,dr)>2.5d0**2)cycle
        dx=x(j,:)-(mass(a)*x(a,:)+mass(b)*x(b,:))/(mass(a)+mass(b))
        if(dot_product(dx,dx)<36.d0)cycle
        dv=v(j,:)-(mass(a)*v(a,:)+mass(b)*v(b,:))/(mass(a)+mass(b))
        if(dot_product(dx,dv)>0.d0)separated=.true.
      end do
      if(separated)return
    end if
    if(k==steps)return
    do i=1,3
      v(i,:)=v(i,:)-inv(i)*g(i,:)
    end do
    x=x+dt*v
  end do
end subroutine
