#include "../benchmarks/common.hpp"
namespace h3=SweepCorridor::internal::h3;
#include <cassert>

/** 自然导数解应满足二阶连续；一般 H3 优化结果只要求一阶连续。 */
void checkNaturalContinuity(const cubic::Geometry& geometry, double length) {
    const auto& knots = geometry.breaks;
    for (std::size_t span = 1; span < geometry.pieces(); ++span) {
        const auto left = cubic::evaluate<3>(geometry.curve(span - 1), 1, knots[span] - knots[span - 1]);
        const auto right = cubic::evaluate<3>(geometry.curve(span), 0, knots[span + 1] - knots[span]);
        assert((left.center - right.center).norm() < 1e-8);
        assert((left.shape - right.shape).norm() < 1e-8);
        assert((left.first - right.first).norm() / length < 1e-8);
        assert((left.shape_first - right.shape_first).norm() / length < 1e-8);
        assert((left.second - right.second).norm() / (length * length) < 1e-8);
        assert((left.shape_second - right.shape_second).norm() / (length * length) < 1e-8);
    }
}

void capDirections(){
  // Correlated cap directions exercise both adding an initially feasible
  // constraint and dropping an initially violated one from the active set.
  auto model=h3::Model::fromSeed({{-2,0,0},{2,0,0}},1,.4,1.5);
  const int n=model.x.size();Eigen::MatrixXd a=Eigen::MatrixXd::Zero(2,n);
  a.block<1,3>(0,0)=h3::inwardCapNormal(model,0).transpose();
  a.block<1,3>(1,n-6)=h3::inwardCapNormal(model,1).transpose();
  for(double rho:{-.8,.8})for(Eigen::Vector2d proposed:{Eigen::Vector2d(-.5,.1),Eigen::Vector2d(-1,-.1)}){
    const Eigen::MatrixXd inverse=Eigen::MatrixXd::Identity(n,n)+rho*(a.row(0).transpose()*a.row(1)+a.row(1).transpose()*a.row(0));
    auto solve=[&](const Eigen::VectorXd& rhs,Eigen::VectorXd& answer){answer=inverse*rhs;};
    Eigen::VectorXd step=a.transpose()*proposed;const auto original=step;
    h3::constrainCapStep(model,model.x,step,solve);
    const Eigen::Vector2d gaps=a*step;assert(gaps.minCoeff()>-1e-12);
    const Eigen::VectorXd force=inverse.ldlt().solve(step-original);
    const Eigen::Vector2d multipliers=a*force;
    assert(multipliers.minCoeff()>-1e-12);
    assert((force-a.transpose()*multipliers).norm()<1e-12);
    assert((gaps.array()*multipliers.array()).abs().maxCoeff()<1e-12);
  }
}
void blockSolve(){
  h3::BlockTridiagonal a(6*10);Eigen::MatrixXd dense=Eigen::MatrixXd::Zero(a.n,a.n);
  for(int i=0;i<10;++i){const h3::Block b=h3::Block::Random();a.diagonal[i]=b*b.transpose()+10*h3::Block::Identity();dense.block<6,6>(6*i,6*i)=a.diagonal[i];
    if(i){a.lower[i-1]=h3::Block::Random();dense.block<6,6>(6*i,6*i-6)=a.lower[i-1];dense.block<6,6>(6*i-6,6*i)=a.lower[i-1].transpose();}}
  assert(a.factor());const Eigen::VectorXd rhs=Eigen::VectorXd::Random(a.n);Eigen::VectorXd answer;a.solveInto(rhs,answer);
  assert((dense*answer-rhs).norm()<1e-12);assert((a.multiply(rhs)-dense*rhs).norm()<1e-12);
}
void exactRepresentation(){
  const auto reference=h3::Model::fromSeed({{0,0,0},{1,.4,0},{2,1,.3}},.4,.4,1.5,{0,.09,.4,.71,1}).geometry();
  h3::Model m(reference);const auto h=m.geometry();double error=0;
  for(int k=0;k<101;++k){const double u=k/100.;const auto a=reference.section(u),b=h.section(u);int span;Eigen::Vector2d weights;const auto c=m.section(m.x,u,span,weights);
    error=std::max({error,(a.center-b.center).norm(),(a.shape-b.shape).norm(),(a.first-b.first).norm(),(a.second-b.second).norm(),(a.shape_second-b.shape_second).norm(),(b.first-c.first).norm(),(b.shape_second-c.shape_second).norm()});}
  assert(error<1e-10);
  for(int i=0;i<m.basis.count;++i)m.x.segment<3>(6*i)+=.003*sc::Vec3::Random();
  const auto moved=m.geometry();double c1=0,c2=0;
  for(int i=1;i<m.basis.count-1;++i){const auto a=cubic::evaluate<3>(moved.curve(i-1),1,m.basis.breaks[i]-m.basis.breaks[i-1]),b=cubic::evaluate<3>(moved.curve(i),0,m.basis.breaks[i+1]-m.basis.breaks[i]);
    const sc::Vec3 point=a.center+.2*a.shape.col(0);
    const auto qa=sc::detail::differential(a,point),qb=sc::detail::differential(b,point);
    assert((qa.gradient-qb.gradient).norm()<1e-9);
    c1=std::max({c1,(a.first-b.first).norm(),(a.shape_first-b.shape_first).norm()});c2=std::max(c2,(a.second-b.second).norm());}
  assert(c1<1e-11&&c2>.01);std::cout<<"representation_error="<<error<<" c1_error="<<c1<<" c2_jump="<<c2<<'\n';
}
void affineOffsetPruning(){
  cubic::SupportGroup g;g.first=0;g.count=1;g.reference.setZero();g.reference[3]=.49;
  g.maps[0]<<0,0,1,0,0,1;g.center_weights[0]=1;
  for(const sc::Vec3& n:{sc::Vec3(0,1,0),sc::Vec3(0,-1,0),sc::Vec3(0,0,1),sc::Vec3(0,0,-1),sc::Vec3(2,.1,.1)}){
    g.supports.push_back({n,1});}
  Eigen::VectorXd x=Eigen::VectorXd::Zero(6);x[3]=x[5]=.05;
  cubic::pruneProjectedSupports(g,x,.02,1);
  assert(!g.supports.back().redundant);
  x[0]=.01;x[3]=x[5]=.5;
  const auto y=g.geometry(x);for(int i=0;i<4;++i){const auto v=g.supports[i].project(y);assert(v[0]>v.tail<2>().norm());}
  const auto violation=g.supports.back().project(y);assert(violation[0]<violation.tail<2>().norm());
}
/** @brief 核对三参数障碍和物理弯曲能的中心差分。
 * @return 无；解析梯度、曲率或边界不符时触发断言。
 */
void mathKernels() {
    constexpr double epsilon = 1e-6;
    const auto evaluate = [](const sc::Vec3& radii) {
        Eigen::Matrix2d matrix;
        matrix << radii.x(), radii.y(), radii.y(), radii.z();
        h3::BarrierJet jet;
        assert(h3::logDetBarrier(matrix, .7, 1, jet));
        return jet;
    };
    const sc::Vec3 radii(.6, -.13, .9);
    const auto barrier = evaluate(radii);
    for (int axis = 0; axis < 3; ++axis) {
        const sc::Vec3 offset = epsilon * sc::Vec3::Unit(axis);
        const auto plus = evaluate(radii + offset), minus = evaluate(radii - offset);
        assert(std::abs((plus.value - minus.value) / (2 * epsilon) - barrier.gradient[axis]) < 1e-8);
        assert(((plus.gradient - minus.gradient) / (2 * epsilon) - barrier.hessian.col(axis)).norm() < 1e-8);
    }
    h3::BarrierJet invalid;
    assert(!h3::logDetBarrier(-Eigen::Matrix2d::Identity(), 1, 1, invalid));

    // 扰动一个世界通道，验证非单位段宽和非单位弧长的缩放。

    const h3::BendingKernel kernel(h3::bendingRule.front(), .37, 4.5, 1.25);
    const h3::V9 acceleration = h3::V9::LinSpaced(-1., 1.);
    const double coefficient = kernel.nodal[0];
    const h3::V9 perturbation = epsilon * coefficient * h3::V9::Unit(h3::worldAxisV);
    const h3::V9 plus = acceleration + perturbation, minus = acceleration - perturbation;
    const double derivative = (kernel.energy(plus) - kernel.energy(minus)) / (2 * epsilon);
    assert(std::abs(derivative - kernel.gradient(acceleration, coefficient)[h3::worldAxisV]) < 1e-8);
    const h3::V9 curvature = (kernel.gradient(plus, coefficient) - kernel.gradient(minus, coefficient)) / (2 * epsilon);
    assert(std::abs(curvature[h3::worldAxisV] - kernel.hessian(coefficient, coefficient)) < 1e-8);
    const sc::Vec3 center = sc::Vec3::Zero(), step(2, 0, 0);
    assert(h3::ballBoundary(center, step, 1).clip(1) == .5);
    assert(h3::coneBoundary({1,0,0}, {0,2,0}).clip(1) == .5);
    assert(h3::spdBoundary(Eigen::Matrix2d::Identity(), -2 * Eigen::Matrix2d::Identity()).clip(1) == .5);
}

/** @brief 检查默认配置、非均匀输入采样、净空、细网格容量和法向推进证书。
 * @return 无；若有效性判断或生成结果与契约不一致则断言失败。
 */
void nativeInitialization() {
    sc::Options options;
    h3::OptimizerSettings settings;
    assert(sc::internal::GeometryOptions{}.isValid() && options.isValid() && settings.isValid());
    assert(options.control_spacing == .4 && options.local_range == 3 && options.min_radius == .03);
    assert(settings.jointBending() == 3 && settings.endBending() == 1);
    settings.bending_weight *= 2;
    assert(settings.jointBending() == 6 && settings.endBending() == 2);
    settings.refresh_fraction = std::numeric_limits<double>::quiet_NaN();
    assert(!settings.isValid());
    settings = {};
    options.local_range = 0;
    assert(!options.isValid());
    options = {};
    const std::vector<sc::Vec3> seed{{0,0,0},{.2,0,0},{2,0,0}};
    const sc::Bounds bounds{{-5,-5,-5},{5,5,5}};
    const sc::ObstacleIndex obstacles({{{1,.8,0},.1}});
    const auto model = h3::Model::fromSeed(seed, .5, obstacles, bounds, options, .6);
    assert(model.basis.count == 5 && model.reference.front() == seed.front() && model.reference.back() == seed.back());
    for (int node = 0; node < model.basis.count; ++node) {
        assert(std::abs(model.reference[node].x() - .5 * node) < 1e-13);
        assert((model.frames[node].transpose()*model.frames[node]).isIdentity(1e-12));
    }
    assert(model.x[h3::stateOffset(2)+h3::radiusXX] < model.x[h3::radiusXX]);
    checkNaturalContinuity(model.geometry(), 2);
    assert(cubic::certify(model.geometry(), {}, 9, settings.regularity(2)).safe());

    // 粗分三段提升后需要七个节点；细分五段只需六个。

    const sc::ObstacleIndex empty({});
    options.max_controls = 6;
    const auto result = sc::Generator(options).generate(seed, empty, bounds);
    assert(result && !result.metrics.coarse_start_used && result.metrics.controls == 6);
    assert(sc::certify(result.corridor,result.support_planes,2).safe());
    assert(!sc::certify(result.corridor,result.support_planes,1e6).safe());
    options.max_controls = 5;
    assert(sc::Generator(options).generate(seed, empty, bounds).status == sc::Status::Capacity);
}

int main(){
  mathKernels();
  nativeInitialization();
  capDirections();
  blockSolve();
  affineOffsetPruning();
  exactRepresentation();
  const std::vector<sc::Vec3> seed{{-2,0,0},{0,.4,.2},{2,.3,.5}};
  sc::Options options;const sc::Bounds bounds{{-10,-10,-10},{10,10,10}};sc::ObstacleIndex empty({});
  auto model=h3::Model::fromSeed(seed,.5,.4,1.5);auto x=model.x;
  for(int i=0;i<model.basis.count;++i)x.segment<3>(6*i)=.003*sc::Vec3(std::sin(i),std::cos(i),std::sin(2*i));
  const auto g=model.geometry(x);const double u=.371;const auto section=g.section(u);
  const sc::Vec3 point=section.point(Eigen::Vector2d(.3,.2));h3::Anchor anchor;anchor.u=u+.01;
  assert(h3::locateAnchor(model,x,point,anchor,true));double anchor_error=0;
  for(int k=0;k<12;++k){const int index=6*anchor.span+k;auto plus=x,minus=x;plus[index]+=1e-6;minus[index]-=1e-6;
    auto ap=anchor,am=anchor;assert(h3::locateAnchor(model,plus,point,ap,false)&&h3::locateAnchor(model,minus,point,am,false));
    anchor_error=std::max(anchor_error,((ap.z-am.z)/2e-6-anchor.derivative.col(k)).norm());}
  std::cerr<<"anchor_error="<<anchor_error<<'\n';assert(anchor_error<2e-6);
  Eigen::VectorXd vg;const double volume=h3::sweptVolume(model,x,&vg);assert(volume>0);double volume_error=0;
  for(int i=0;i<x.size();++i){auto plus=x,minus=x;plus[i]+=1e-6;minus[i]-=1e-6;
    const double fd=(h3::sweptVolume(model,plus)-h3::sweptVolume(model,minus))/2e-6;
    volume_error=std::max(volume_error,std::abs(fd-vg[i]));}assert(volume_error<2e-6);
  cubic::QueryCache cache;cubic::CoverMetrics metrics;cubic::Deadline deadline(10000,cubic::Clock::now());
  cubic::CoverLayout layout(model.basis.breaks,seed,bounds,options);
  auto planes=cubic::mapCover(g,empty,bounds,options,cache,metrics,deadline,layout,false);
  h3::OptimizerSettings settings;
  h3::Problem problem(model,planes,seedLength(seed),options,settings,{},nullptr,true);
  // Force two-node subdivision rows in addition to one-node endpoint rows.
  auto subplanes=planes;for(auto& p:subplanes){p.begin=.13;p.end=.81;}
  planes.insert(planes.end(),subplanes.begin(),subplanes.end());
  h3::Problem subdivided(model,planes,seedLength(seed),options,settings);
  const double mu=.001;Eigen::VectorXd gradient;h3::BlockTridiagonal hessian;
  const double value=subdivided.objective(x,mu,&gradient,&hessian);assert(std::isfinite(value));
  double gradient_error=0,hessian_error=0;
  for(int i=0;i<x.size();++i){auto plus=x,minus=x;plus[i]+=1e-6;minus[i]-=1e-6;Eigen::VectorXd gp,gm;
    const double fp=subdivided.objective(plus,mu,&gp),fm=subdivided.objective(minus,mu,&gm);
    gradient_error=std::max(gradient_error,std::abs((fp-fm)/2e-6-gradient[i]));
    Eigen::VectorXd unit=Eigen::VectorXd::Zero(x.size());unit[i]=1;
    hessian_error=std::max(hessian_error,((gp-gm)/2e-6-hessian.multiply(unit)).norm());}
  assert(gradient_error<1e-5&&hessian_error<1e-4);
  Eigen::VectorXd direction=Eigen::VectorXd::LinSpaced(x.size(),-.01,.01);const auto line=subdivided.prepareLine(x,direction,mu);
  for(double alpha:{0.,.2,.7,1.})assert(std::abs(line.delta(alpha)-(subdivided.objective(x+alpha*direction,mu)-value))<1e-10);
  const auto polynomial=h3::volumeLine(model,x,direction);
  for(double alpha:{-.8,.2,.7,1.})assert(std::abs(alpha*(polynomial[0]+alpha*(polynomial[1]+alpha*polynomial[2]))-(h3::sweptVolume(model,x+alpha*direction)-volume))<1e-10);
  const auto natural=h3::naturalJets(model);const auto saved=model.jets;model.jets=natural;model.cacheQuadrature();
  checkNaturalContinuity(model.geometry(), seedLength(seed));
  model.jets = saved;
  model.cacheQuadrature();
  h3::JetMetrics jm;h3::updateJets(model,planes,jm,deadline,false,settings.regularity(seedLength(seed)));assert(cubic::certify(model.geometry(),planes).safe());
  const std::vector<sc::Vec3> straight{{-2,0,0},{2,0,0}};
  auto result=h3::generate(straight,empty,bounds,options,settings);
  std::cout<<sc::statusName(result.status)<<' '<<result.message<<'\n';assert(result.status==sc::Status::Success);
  assert(cubic::certify(result.corridor,result.cover).safe());
  assert(result.corridor.section(0).center.x() < -2.1 && result.corridor.section(1).center.x()>2.1);
  // Only 8 mm of longitudinal space exists outside this start. Expansion
  // must stop at the same world boundary, without a special endpoint rule.
  const sc::Bounds near_wall{{-2.26,-10,-10},{10,10,10}};
  auto bounded=h3::generate(straight,empty,near_wall,options,settings);
  assert(bounded.status==sc::Status::Success&&cubic::certify(bounded.corridor,bounded.cover).safe());
  assert(bounded.corridor.section(0).center.x()>=-2.008-1e-8);
  assert(bounded.corridor.section(0).center.x()<=-2+1e-8);
  std::cout<<"anchor_derivative_error="<<anchor_error<<" volume_gradient_error="<<volume_error
           <<" support_gradient_error="<<gradient_error<<" support_hessian_error="<<hessian_error
           <<" start="<<result.corridor.section(0).center.transpose()<<" end="<<result.corridor.section(1).center.transpose()<<'\n';
}
