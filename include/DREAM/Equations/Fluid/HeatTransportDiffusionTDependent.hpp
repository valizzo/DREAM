#ifndef _DREAM_EQUATIONS_FLUID_HEAT_TRANSPORT_DIFFUSION_T_DEPENDENT_HPP
#define _DREAM_EQUATIONS_FLUID_HEAT_TRANSPORT_DIFFUSION_T_DEPENDENT_HPP

#include "DREAM/Settings/OptionConstants.hpp"
#include "FVM/Equation/DiffusionTerm.hpp"
#include "FVM/Grid/Grid.hpp"
#include "FVM/Interpolator1D.hpp"
#include "FVM/UnknownQuantityHandler.hpp"

namespace DREAM {
    /**
     * Heat diffusion d/dr( V' * (3/2) n_cold * D(T_cold,n_cold) * dT_cold/dr ) where
     * D = D_ref * f(T_cold, n_cold) and D_ref is a reference coefficient defined at T_ref.
     * The closure f is selected by 'closure'; derived classes may supply D_ref by
     * overriding GetBaseDiffusion() (e.g. the NN transport model).
     */
    class HeatTransportDiffusionTDependent : public FVM::DiffusionTerm {
    private:
        FVM::Interpolator1D *coeffD;
        FVM::UnknownQuantityHandler *unknowns;
        real_t Tref;
        enum OptionConstants::eqterm_heat_transport_closure closure;
        real_t *dDdn=nullptr;
        real_t *dDdT=nullptr;

        len_t id_n_cold, id_T_cold;

        void AllocateDiffCoeff();
        virtual void SetPartialDiffusionTerm(len_t, len_t) override;

    protected:
        virtual const real_t *GetBaseDiffusion(real_t time) { return this->coeffD->Eval(time); }

        /**
         * Evaluate the closure factor f and its partial derivatives at radial flux
         * grid point 'ir', given face-interpolated n_cold and T_cold.
         *
         * To add a new closure (e.g. a generalized collisional model reducing the
         * free-streaming value at high collisionality), add an enum value and a
         * case here. Extra inputs (Coulomb logarithm, qR0, correlation lengths, ...)
         * should be read from 'unknowns'/the radial grid in this function so that
         * the settings/IO interface remains unchanged.
         */
        void EvaluateClosure(len_t ir, real_t n, real_t T, real_t *f, real_t *dfdn, real_t *dfdT) const;

    public:
        HeatTransportDiffusionTDependent(
            FVM::Grid*, FVM::Interpolator1D*, FVM::UnknownQuantityHandler*, real_t,
            enum OptionConstants::eqterm_heat_transport_closure closure=OptionConstants::EQTERM_HEAT_TRANSPORT_CLOSURE_SQRT_T
        );
        ~HeatTransportDiffusionTDependent();

        real_t GetReferenceTemperature() const { return this->Tref; }
        enum OptionConstants::eqterm_heat_transport_closure GetClosure() const { return this->closure; }
        void EvaluateClosureOnFluxGrid(const real_t *ncold, const real_t *Tcold, real_t *f) const;

        virtual bool GridRebuilt() override;
        virtual void Rebuild(const real_t, const real_t, FVM::UnknownQuantityHandler*) override;
    };
}

#endif/*_DREAM_EQUATIONS_FLUID_HEAT_TRANSPORT_DIFFUSION_T_DEPENDENT_HPP*/
