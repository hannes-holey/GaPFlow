#
# Copyright 2026 Christoph Huber
#
# ### MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#

"""Term library: `<family>/<residual>.py` holds all terms of a residual, see `GaPFlow.solver_implicit.terms.term`.

This file defines the DOFs and the term sets built from them: equations (with DOFs) and optional modules.
"""
from . import gen_reynolds, hans, reynolds, shared
from ...terms import Dof, TermSet

JX = Dof('jx', grid='Q2', res='mom_x')
JY = Dof('jy', grid='Q2', res='mom_y')
P = Dof('p', grid='Q1', res='mass')
THETA = Dof('theta', grid='Q1', res='compl')
XI = Dof('xi', grid='Q1', res='oss_proj')


# -----------------------------------------------------------------------------
# Height-averaged Navier-Stokes
# -----------------------------------------------------------------------------

HANS = TermSet('HANS', dofs=[JX, JY, P], terms=[
    hans.mass.storage, hans.mass.flux_x, hans.mass.flux_y, hans.mass.flux_x_h, hans.mass.flux_y_h,
    hans.mom_x.pressure, hans.mom_x.storage,
    hans.mom_y.pressure, hans.mom_y.storage])

HANS_CAV = TermSet('HANS_CAV', dofs=[JX, JY, P, THETA], terms=[
    hans.mass.cav_storage, hans.mass.cav_flux_x, hans.mass.cav_flux_y,
    hans.mass.cav_flux_x_h, hans.mass.cav_flux_y_h,
    shared.compl.fischer_burmeister,
    hans.mom_x.pressure, hans.mom_x.storage,
    hans.mom_y.pressure, hans.mom_y.storage])

HANS_WALL_STRESS = TermSet('HANS_WALL_STRESS', terms=[
    hans.mom_x.wall_stress, hans.mom_y.wall_stress])

HANS_CAV_WALL_STRESS = TermSet('HANS_CAV_WALL_STRESS', terms=[
    hans.mom_x.cav_wall_stress, hans.mom_y.cav_wall_stress])

HANS_WALL_PRESSURE = TermSet('HANS_WALL_PRESSURE', terms=[
    hans.mom_x.wall_pressure, hans.mom_y.wall_pressure])

HANS_VISCOUS = TermSet('HANS_VISCOUS', terms=[
    hans.mom_x.viscous_x, hans.mom_x.viscous_y,
    hans.mom_y.viscous_x, hans.mom_y.viscous_y])

HANS_INERTIA = TermSet('HANS_INERTIA', terms=[
    hans.mom_x.convection_x, hans.mom_x.convection_y, hans.mom_x.convection_x_h, hans.mom_x.convection_y_h,
    hans.mom_y.convection_x, hans.mom_y.convection_y, hans.mom_y.convection_x_h, hans.mom_y.convection_y_h])

HANS_BODY_FORCE = TermSet('HANS_BODY_FORCE', terms=[
    hans.mom_x.body_force, hans.mom_y.body_force])

HANS_SQUEEZE = TermSet('HANS_SQUEEZE', terms=[
    hans.mass.squeeze, hans.mom_x.squeeze, hans.mom_y.squeeze])

HANS_CAV_SQUEEZE = TermSet('HANS_CAV_SQUEEZE', terms=[
    hans.mass.cav_squeeze, hans.mom_x.squeeze, hans.mom_y.squeeze])

HANS_CAV_AD = TermSet('HANS_CAV_AD', terms=[
    hans.mass.ad_theta_x, hans.mass.ad_theta_y])

HANS_CAV_OSS = TermSet('HANS_CAV_OSS', dofs=[XI], terms=[
    hans.oss_proj.advection_x, hans.oss_proj.advection_y, hans.oss_proj.projection,
    hans.mass.oss_x_theta_x, hans.mass.oss_x_theta_y, hans.mass.oss_y_theta_x, hans.mass.oss_y_theta_y,
    hans.mass.oss_x_xi, hans.mass.oss_y_xi])

HANS_CAV_FC = TermSet('HANS_CAV_FC', terms=[
    hans.mass.fc_theta_x, hans.mass.fc_theta_y])

HANS_CAV_UPG = TermSet('HANS_CAV_UPG', terms=[
    hans.mass.upg_x_flux_x, hans.mass.upg_x_flux_y, hans.mass.upg_x_flux_x_h, hans.mass.upg_x_flux_y_h,
    hans.mass.upg_y_flux_x, hans.mass.upg_y_flux_y, hans.mass.upg_y_flux_x_h, hans.mass.upg_y_flux_y_h,
    hans.mass.upg_x_storage, hans.mass.upg_y_storage])

HANS_CAV_UPG_SQUEEZE = TermSet('HANS_CAV_UPG_SQUEEZE', terms=[
    hans.mass.upg_x_squeeze, hans.mass.upg_y_squeeze])


# -----------------------------------------------------------------------------
# Reynolds equation
# -----------------------------------------------------------------------------

REY = TermSet('REY', dofs=[P], terms=[
    reynolds.mass.storage, reynolds.mass.poiseuille_x, reynolds.mass.poiseuille_y,
    reynolds.mass.couette_x, reynolds.mass.couette_y])

REY_CAV = TermSet('REY_CAV', dofs=[P, THETA], terms=[
    reynolds.mass.cav_storage, reynolds.mass.poiseuille_x, reynolds.mass.poiseuille_y,
    reynolds.mass.cav_couette_x_theta, reynolds.mass.cav_couette_x_rho, reynolds.mass.cav_couette_x_h,
    reynolds.mass.cav_couette_y,
    shared.compl.fischer_burmeister])

REY_CAV_UPG = TermSet('REY_CAV_UPG', terms=[
    reynolds.mass.upg_storage,
    reynolds.mass.upg_couette_x_theta, reynolds.mass.upg_couette_x_rho, reynolds.mass.upg_couette_x_h,
    reynolds.mass.upg_poiseuille_x_rho, reynolds.mass.upg_poiseuille_x_h, reynolds.mass.upg_poiseuille_x_eta])

GEN_REY = TermSet('GEN_REY', dofs=[P, THETA], terms=[
    gen_reynolds.mass.storage, gen_reynolds.mass.poiseuille_x, gen_reynolds.mass.poiseuille_y,
    gen_reynolds.mass.couette_x, gen_reynolds.mass.couette_y,
    shared.compl.fischer_burmeister])

GEN_REY_UPG = TermSet('GEN_REY_UPG', terms=[
    gen_reynolds.mass.upg_storage,
    gen_reynolds.mass.upg_couette_x_theta, gen_reynolds.mass.upg_couette_x_rho, gen_reynolds.mass.upg_couette_x_h,
    gen_reynolds.mass.upg_poiseuille_x])


SETS = {s.name: s for s in (
    HANS, HANS_CAV, HANS_WALL_STRESS, HANS_CAV_WALL_STRESS, HANS_WALL_PRESSURE, HANS_VISCOUS, HANS_INERTIA,
    HANS_BODY_FORCE, HANS_SQUEEZE, HANS_CAV_SQUEEZE, HANS_CAV_AD, HANS_CAV_OSS, HANS_CAV_FC, HANS_CAV_UPG,
    HANS_CAV_UPG_SQUEEZE,
    REY, REY_CAV, REY_CAV_UPG, GEN_REY, GEN_REY_UPG)}
