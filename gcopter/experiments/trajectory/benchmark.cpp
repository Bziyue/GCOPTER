// SPDX-License-Identifier: MIT
#include "optimization_core.hpp"
std::string hash(const Eigen::VectorXd& x) {
  uint64_t h=14695981039346656037ull;
  auto bytes=reinterpret_cast<const unsigned char*>(x.data());
  for(size_t i=0;i<size_t(x.size())*sizeof(double);++i) h=(h^bytes[i])*1099511628211ull;
  std::ostringstream out;out<<std::hex<<h;return out.str();
}
int main(int argc,char**argv) {try {
  if(argc!=19) throw std::runtime_error("seed map output xmin ymin zmin xmax ymax zmax resolution repeats spacing weight steps gradient_check max_iterations constraint depth");
  auto seed=read(argv[1]),points=read(argv[2]);
  Bounds bounds{Vec3(std::stod(argv[4]),std::stod(argv[5]),std::stod(argv[6])),
                Vec3(std::stod(argv[7]),std::stod(argv[8]),std::stod(argv[9]))};
  const double resolution = std::stod(argv[10]);
  double radius=std::sqrt(3)*resolution/2, spacing=std::stod(argv[12]),weight=std::stod(argv[13]);
  int repeats=std::stoi(argv[11]),steps=std::stoi(argv[14]); bool check=std::stoi(argv[15]);int max_iterations=std::stoi(argv[16]);
  std::string constraint=argv[17];int depth=std::stoi(argv[18]);
  if((constraint!="bezier"&&constraint!="sampled"&&constraint!="bezier-controls")||depth<0||depth>5)throw std::runtime_error("invalid constraint mode or depth (0..5)");
  const bool bezier=constraint!="sampled";
  const bool profile=std::getenv("GCOPTER_PROFILE")&&std::string(std::getenv("GCOPTER_PROFILE"))=="1";
  if(seed.size()<2||points.empty()||repeats<1||!std::isfinite(spacing)||spacing<=0||!std::isfinite(weight)||weight<=0||!std::isfinite(radius)||radius<=0||max_iterations<1||steps<2||!bounds.lower.allFinite()||!bounds.upper.allFinite()||!(bounds.upper.array()>bounds.lower.array()).all())
    throw std::runtime_error("invalid benchmark inputs");
  for(size_t i=1;i<seed.size();++i)if((seed[i]-seed[i-1]).norm()<1e-10)throw std::runtime_error("duplicate seed point");
  std::filesystem::path dir=argv[3];std::filesystem::create_directories(dir);
  auto clock = Clock::now();
  const auto index = ObstacleIndex::fromOccupiedVoxels(points, resolution);
  const double index_ms = ms(clock);
  Options options;options.control_spacing=.4;options.min_radius=.03;options.budget_ms=10000;
  options.robot_radius=.2;options.safety_margin=.05;options.local_range=3;options.local_progress=7;
  double diagonal=0;for(auto b:expansionBoxes(seed,bounds,3,.252))diagonal=std::max(diagonal,(b.bounds.upper-b.bounds.lower).norm());
  options.max_radius=.5*diagonal+.001;options.max_offset=diagonal+.001;
  auto direct=SweepCorridor::Generator(options).generate(seed,index,bounds);
  if(!direct)throw std::runtime_error(direct.message);
  if(!SweepCorridor::certify(direct.corridor,direct.support_planes).safe())throw std::runtime_error("certificate failed");
  const auto firi = generateFiri(seed, points, bounds, radius, .25, 3);
  int disconnected = 0, empty_polys = 0;
  double seed_outside = 0;
  {
    Vec3 interior,grad_seed;
    for(const auto& h:firi.polys)if(!geo_utils::findInterior(h,interior))++empty_polys;
    for(size_t i=1;i<firi.polys.size();++i)if(!geo_utils::overlap(firi.polys[i-1],firi.polys[i]))++disconnected;
    for(size_t i=1;i<seed.size();++i)for(int k=0;k<=100;++k)
      seed_outside=std::max(seed_outside,polyDistance(firi.polys,seed[i-1]+(seed[i]-seed[i-1])*(k/100.),grad_seed));
  }
  std::vector<double> arc{0};for(size_t i=1;i<seed.size();++i)arc.push_back(arc.back()+(seed[i]-seed[i-1]).norm());
  const int pieces=std::max(2,int(std::ceil(arc.back()/spacing)));
  SplineTrajectory::SplineInput<3> problem;
  problem.waypoints.resize(pieces+1,3);
  for(int i=0;i<=pieces;++i) {
    double s=arc.back()*i/pieces;auto it=std::upper_bound(arc.begin(),arc.end(),s);
    int k=std::clamp(int(it-arc.begin())-1,0,int(seed.size())-2);
    problem.waypoints.row(i)=(seed[k]+(seed[k+1]-seed[k])*((s-arc[k])/(arc[k+1]-arc[k]))).transpose();
  }
  problem.durations.assign(pieces,arc.back()/pieces/2.0);
  Polys empty(1);empty[0].resize(0,4);Eigen::VectorXi ids=Eigen::VectorXi::Zero(pieces);
  Eigen::VectorXd limits(5),weights(5);limits<<4,2.1,1.05,2,12;weights<<0,1e4,1e4,1e4,1e5;
  std::ofstream out(dir/"runs.jsonl");out<<std::setprecision(12);
  std::string expected_hash;
  for(int rep=-1;rep<repeats;++rep) for(int order=0;order<2;++order) {
    const bool ellipse = (rep + order + 2) % 2;
    const std::string name = ellipse ? "H3" : "firi";
    auto audit=[&](const Vec3& p,double u){return tubeValue(direct.corridor,p,u);};
    const std::string query_mode="cubic-first",geometry_mode="h3";
    const double generation_ms=ellipse?direct.metrics.total_ms:firi.total_ms;
    clock = Clock::now();
    Run run;
    SplineTrajectory::OptimizerOptions config;
    config.energy_weight = 1;
    config.duration_weight = 20;
    config.integration_steps = steps;
    Run::Objective costs{run.cost, {&run}};
    if (!run.optimizer.prepare(problem, config, costs))
        throw std::runtime_error("prepare failed");
    run.query=std::make_unique<BenchmarkTubeQuery>(direct.corridor,profile);
    run.cost.query=run.query.get();
    flatness::FlatnessMap flat;flat.reset(.61,9.8,.70,.80,.01,.0001);
    run.cost.dynamics.reset(&empty,&ids,.01,limits,weights,&flat);
    run.cost.pieces=pieces;run.cost.polys=&firi.polys;run.cost.steps=steps;run.cost.ellipse=ellipse;run.cost.weight=weight;
    Eigen::VectorXd x=run.optimizer.initialGuess(),g(x.size());
    run.cost.bezier=bezier;
    run.cost.keep_tube_integral=constraint=="bezier";
    if(bezier) {
      if(!run.optimizer.update(x))throw std::runtime_error("initial spline failed");
      run.cost.dynamics.penalty_weights(1)=0;
      run.bezier_cost.position.cost=&run.cost;
      run.bezier_cost.position.assign(run.optimizer.polynomial(),depth);
      if (!run.bezier_cost.prepare(pieces, depth, limits(0), weights(1), .01))
          throw std::runtime_error("invalid penalty topology");
    }
    std::string init_hash=hash(x);if(expected_hash.empty())expected_hash=init_hash;
    if(expected_hash!=init_hash)throw std::runtime_error("initial vector mismatch");
    double prepare_ms=ms(clock),gradient_error=-1;
    if(rep==-1 && order==0) {
      std::ofstream initial(dir/"initial_waypoints.csv");initial<<std::setprecision(17)<<"x,y,z,duration_to_next\n";
      for(int i=0;i<=pieces;++i)initial<<problem.waypoints(i,0)<<','<<problem.waypoints(i,1)<<','<<problem.waypoints(i,2)<<','<<(i<pieces?problem.durations[i]:0)<<'\n';
    }
    if(check&&rep==-1) {
      if (!run.optimizer.evaluate(x, g, costs))
          throw std::runtime_error("invalid gradient check candidate");
      const double tolerance = 1e-4 * std::max(1e-9, g.stableNorm());
      const auto result = SplineTrajectory::checkGradients(run.optimizer, x, costs, 1e-6, tolerance);
      gradient_error = result.relative_error;
      std::cerr << name << " gradient relative error " << gradient_error << '\n';
      if (!result || !(gradient_error < 1e-4))
          throw std::runtime_error("gradient check failed");
    }
    lbfgs::lbfgs_parameter_t params;params.mem_size=64;params.past=3;params.delta=1e-6;
    params.g_epsilon=0;params.min_step=1e-32;params.max_iterations=max_iterations;
    run.query->reset();
    double objective=0;clock=Clock::now();
    int status=lbfgs::lbfgs_optimize(x,objective,Run::evaluate,nullptr,Run::progress,&run,params);
    const double optimize_ms = ms(clock);
    const auto profile_stats = run.query->stats;
    if (!std::isfinite(Run::evaluate(&run, x, g)))
        throw std::runtime_error("invalid accepted spline");
    const auto energy = run.optimizer.energy();
    if (!energy)
        throw std::runtime_error("invalid accepted energy");
    const auto& trajectory=run.optimizer.polynomial();
    double optimization_sample_violation=0;
    for(int seg=0;seg<pieces;++seg) {
      double start=0;for(int k=0;k<seg;++k)start+=run.optimizer.parameters().durations[k];
      for(int k=0;k<=steps;++k) {
        Vec3 point=trajectory.evaluate(start+run.optimizer.parameters().durations[seg]*k/steps),grad;
        double violation=ellipse?audit(point,(seg+double(k)/steps)/pieces).radial:polyDistance(firi.polys,point,grad);
        optimization_sample_violation=std::max(optimization_sample_violation,violation);
      }
    }
    double duration=trajectory.duration(),length=0,max_speed=0,max_acc=0,max_rate=0,max_tilt=0,min_thrust=1e10,max_thrust=0,max_plane=0,max_corridor=0,penetration=0;
    int inverse_failures=0;
    std::ofstream csv;if(rep==0){csv.open(dir/(name+"_trajectory.csv"));csv<<"t,x,y,z,vx,vy,vz,ax,ay,az\n";csv<<std::setprecision(12);}
    Vec3 previous=trajectory.evaluate(0);std::vector<int> near;double t0=0;
    auto sampler = trajectory.makeSampler<3>();
    // Audit >=4x optimization samples and <=5 ms time step; not a continuous certificate.
    for(int seg=0;seg<pieces;++seg) {
      double T=run.optimizer.parameters().durations[seg];int n=std::max(4*steps,int(std::ceil(T/.005)));
      for(int k=0;k<=n;++k) {
        double t=t0+T*k/n,u=(seg+double(k)/n)/pieces;
        const auto [p, v, a, j] = sampler.evaluateDerivatives(t);
        length+=(p-previous).norm();previous=p;max_speed=std::max(max_speed,v.norm());max_acc=std::max(max_acc,a.norm());
        auto state=traj_opt_components::evaluateFlatnessPenaltyState(&flat,v,a,j);
        max_rate=std::max(max_rate,state.angular_rate.norm());
        max_tilt=std::max(max_tilt,std::acos(std::clamp(1-2*(state.quaternion(1)*state.quaternion(1)+state.quaternion(2)*state.quaternion(2)),-1.,1.)));
        min_thrust=std::min(min_thrust,state.thrust);max_thrust=std::max(max_thrust,state.thrust);
        Vec3 grad;
        if(ellipse) {
          auto tube=audit(p,u);
          inverse_failures+=!tube.valid;
          max_plane=std::max(max_plane,std::abs(tube.plane));
          max_corridor=std::max(max_corridor,tube.radial);
        } else max_corridor=std::max(max_corridor,polyDistance(firi.polys,p,grad));
        index.query(p-Vec3::Constant(.25),p+Vec3::Constant(.25),near);
        for (int id : near)
            penetration = std::max(penetration, .25 - index.pointDistance(id, p));
        penetration=std::max({penetration,(bounds.lower.array()+.25-p.array()).maxCoeff(),(p.array()-bounds.upper.array()+.25).maxCoeff()});
        if(csv)csv<<t<<','<<p.x()<<','<<p.y()<<','<<p.z()<<','<<v.x()<<','<<v.y()<<','<<v.z()<<','<<a.x()<<','<<a.y()<<','<<a.z()<<'\n';
      }t0+=T;
    }
    bool feasible=inverse_failures==0&&penetration<=1e-6&&max_plane<=.005&&max_corridor<=.005&&max_speed<=4.04&&max_rate<=2.121&&max_tilt<=1.0605&&min_thrust>=1.98&&max_thrust<=12.12;
    out<<"{\"method\":\""<<name<<"\",\"repeat\":"<<rep<<",\"pieces\":"<<pieces<<",\"initial_hash\":\""<<init_hash<<"\",\"status\":"<<status
       <<",\"tube_mode\":\""<<query_mode<<"\",\"profile_enabled\":"<<(profile?"true":"false")
       <<",\"objective_eval_ms\":"<<profile_stats.objective_ms<<",\"integral_callback_ms\":"<<profile_stats.integral_ms
       <<",\"dynamics_callback_ms\":"<<profile_stats.dynamics_ms<<",\"coefficient_callback_ms\":"<<profile_stats.coefficient_ms
       <<",\"spline_mapping_other_ms\":"<<profile_stats.objective_ms-profile_stats.integral_ms-profile_stats.coefficient_ms
       <<",\"tube_query_ms\":"<<profile_stats.tube_ms

       <<",\"constraint\":\""<<constraint<<"\",\"bezier_depth\":"<<depth
       <<",\"tube_integral_retained\":"<<(bezier&&ellipse&&run.cost.keep_tube_integral?"true":"false")
       <<",\"control_position_violation_m\":"<<run.bezier_cost.max_position_violation
       <<",\"control_speed_violation_mps\":"<<run.bezier_cost.max_speed_violation
       <<",\"iterations\":"<<run.iterations<<",\"evaluations\":"<<run.evaluations<<",\"index_ms\":"<<index_ms<<",\"corridor_ms\":"<<generation_ms
       <<",\"prepare_ms\":"<<prepare_ms<<",\"optimize_ms\":"<<optimize_ms<<",\"objective\":"<<objective
       <<",\"duration_s\":"<<duration<<",\"length_m\":"<<length<<",\"jerk_energy\":"<<energy.value()<<",\"max_speed\":"<<max_speed<<",\"max_acceleration\":"<<max_acc
       <<",\"max_body_rate\":"<<max_rate<<",\"max_tilt\":"<<max_tilt<<",\"min_thrust\":"<<min_thrust<<",\"max_thrust\":"<<max_thrust
       <<",\"optimization_sample_violation_m\":"<<optimization_sample_violation<<",\"max_plane_error_m\":"<<max_plane<<",\"max_corridor_error_m\":"<<max_corridor<<",\"max_penetration_m\":"<<penetration
       <<",\"firi_disconnected_neighbors\":"<<disconnected<<",\"firi_empty_polys\":"<<empty_polys<<",\"firi_seed_outside_m\":"<<seed_outside
       <<",\"inverse_failures\":"<<inverse_failures<<",\"gradient_relative_error\":"<<gradient_error<<",\"sampled_feasible\":"<<(feasible?"true":"false")
       <<",\"shape_mode\":\""<<geometry_mode<<"\"}\n";out.flush();
    std::cerr<<name<<" rep "<<rep<<" "<<optimize_ms<<"ms feasible="<<feasible<<" plane="<<max_plane<<" corridor="<<max_corridor<<" collision="<<penetration<<'\n';
  }
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
