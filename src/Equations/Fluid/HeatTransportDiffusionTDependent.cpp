/**
 * Implementation of prescribed heat diffusion D_ref * f(T_cold, n_cold), where
 * D_ref is a reference coefficient defined at T_ref and f is a selectable closure.
 */

#include <algorithm>
#include <cmath>
#include "DREAM/Constants.hpp"
#include "DREAM/Equations/Fluid/HeatTransportDiffusionTDependent.hpp"
#include "DREAM/Settings/Settings.hpp"
#include "FVM/Grid/Grid.hpp"
#include "FVM/Interpolator1D.hpp"


using namespace DREAM;


HeatTransportDiffusionTDependent::HeatTransportDiffusionTDependent(
    FVM::Grid *grid, FVM::Interpolator1D *D,
    FVM::UnknownQuantityHandler *unknowns, real_t Tref,
    enum OptionConstants::eqterm_heat_transport_closure closure
) : FVM::DiffusionTerm(grid), coeffD(D), unknowns(unknowns), Tref(Tref), closure(closure) {

    SetName("HeatTransportDiffusionTDependent");

    if (!std::isfinite(Tref) || Tref <= 0)
        throw SettingsException("Temperature-dependent heat diffusion requires a finite T_ref > 0.");
    switch (closure) {
        case OptionConstants::EQTERM_HEAT_TRANSPORT_CLOSURE_SQRT_T: break;
        default:
            throw SettingsException("Unrecognized heat transport closure: %d.", (int)closure);
    }

    this->id_n_cold = unknowns->GetUnknownID(OptionConstants::UQTY_N_COLD);
    this->id_T_cold = unknowns->GetUnknownID(OptionConstants::UQTY_T_COLD);

    AddUnknownForJacobian(unknowns, this->id_n_cold);
    AddUnknownForJacobian(unknowns, this->id_T_cold);

    AllocateDiffCoeff();
}


HeatTransportDiffusionTDependent::~HeatTransportDiffusionTDependent() {
    delete this->coeffD;
    delete [] this->dDdn;
    delete [] this->dDdT;
}


void HeatTransportDiffusionTDependent::AllocateDiffCoeff() {
    const len_t nr = this->grid->GetNr();
    this->dDdn = new real_t[nr+1];
    this->dDdT = new real_t[nr+1];
}


bool HeatTransportDiffusionTDependent::GridRebuilt() {
    this->FVM::DiffusionTerm::GridRebuilt();

    delete [] this->dDdn;
    delete [] this->dDdT;
    AllocateDiffCoeff();

    return true;
}


void HeatTransportDiffusionTDependent::EvaluateClosure(
    len_t, real_t, real_t T, real_t *f, real_t *dfdn, real_t *dfdT
) const {
    switch (this->closure) {
        case OptionConstants::EQTERM_HEAT_TRANSPORT_CLOSURE_SQRT_T: {
            const real_t TSafe = std::max(T, (real_t)1e-12);
            *f    = sqrt(TSafe / this->Tref);
            *dfdn = 0;
            *dfdT = 1.0 / (2.0 * sqrt(TSafe * this->Tref));
        } break;

        default:
            throw SettingsException("Unrecognized heat transport closure: %d.", (int)this->closure);
    }
}


/**
 * Evaluate the closure factor on the radial flux grid (for diagnostics), using
 * the same cell-to-face interpolation as Rebuild().
 */
void HeatTransportDiffusionTDependent::EvaluateClosureOnFluxGrid(
    const real_t *ncold, const real_t *Tcold, real_t *f
) const {
    const len_t nr = this->grid->GetNr();
    for (len_t ir = 0; ir < nr+1; ir++) {
        real_t n=0, T=0, dfdn, dfdT;
        if(ir<nr) {
            n += deltaRadialFlux[ir] * ncold[ir];
            T += deltaRadialFlux[ir] * Tcold[ir];
        }
        if(ir>0) {
            n += (1-deltaRadialFlux[ir]) * ncold[ir-1];
            T += (1-deltaRadialFlux[ir]) * Tcold[ir-1];
        }
        EvaluateClosure(ir, n, T, f+ir, &dfdn, &dfdT);
    }
}


void HeatTransportDiffusionTDependent::Rebuild(
    const real_t t, const real_t, FVM::UnknownQuantityHandler *unknowns
) {
    const real_t *D = this->GetBaseDiffusion(t);
    const len_t nr = this->grid->GetNr();

    const real_t *ncold = unknowns->GetUnknownData(this->id_n_cold);
    const real_t *Tcold = unknowns->GetUnknownData(this->id_T_cold);

    for (len_t ir = 0; ir < nr+1; ir++) {
        real_t n=0, T=0;
        if(ir<nr) {
            n += deltaRadialFlux[ir] * ncold[ir];
            T += deltaRadialFlux[ir] * Tcold[ir];
        }
        if(ir>0) {
            n += (1-deltaRadialFlux[ir]) * ncold[ir-1];
            T += (1-deltaRadialFlux[ir]) * Tcold[ir-1];
        }

        real_t f, dfdn, dfdT;
        EvaluateClosure(ir, n, T, &f, &dfdn, &dfdT);
        const real_t coeff = 1.5 * Constants::ec * D[ir];

        this->dDdn[ir] = coeff * (f + n*dfdn);
        this->dDdT[ir] = coeff * n * dfdT;

        Drr(ir, 0, 0) += coeff * f * n;
    }
}


void HeatTransportDiffusionTDependent::SetPartialDiffusionTerm(
    len_t derivId, len_t
) {
    ResetDifferentiationCoefficients();

    const len_t nr = this->grid->GetNr();
    if (derivId == this->id_n_cold) {
        for (len_t ir = 0; ir < nr+1; ir++)
            dDrr(ir, 0, 0) = this->dDdn[ir];
    } else if (derivId == this->id_T_cold) {
        for (len_t ir = 0; ir < nr+1; ir++)
            dDrr(ir, 0, 0) = this->dDdT[ir];
    }
}
