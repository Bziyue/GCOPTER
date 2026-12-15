// SPDX-License-Identifier: MIT
#include <QCheckBox>
#include <QFrame>
#include <QGridLayout>
#include <QJsonDocument>
#include <QJsonObject>
#include <QLabel>
#include <QPainter>
#include <QPushButton>
#include <QSignalBlocker>
#include <QSlider>
#include <QScrollArea>
#include <QTimer>
#include <QVBoxLayout>
#include <pluginlib/class_list_macros.hpp>
#include <rviz_common/display_context.hpp>
#include <rviz_common/display_group.hpp>
#include <rviz_common/panel.hpp>
#include <rviz_common/render_panel.hpp>
#include <rviz_common/ros_integration/ros_node_abstraction_iface.hpp>
#include <rviz_common/view_manager.hpp>
#include <rviz_rendering/render_window.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/string.hpp>

namespace gcopter {
class CorridorPanel final : public rviz_common::Panel {
 public:
  explicit CorridorPanel(QWidget* parent = nullptr) : Panel(parent) {
    setObjectName("CorridorPanel");
    setMinimumWidth(320);
    setMaximumWidth(390);
    setStyleSheet(
        "#CorridorPanel { background:#f7f9fc; }"
        "#CorridorPanel QLabel { color:#243449; background:transparent; }"
        "#CorridorPanel QFrame#card { background:white; border:1px solid #dce4ed; border-radius:10px; }"
        "#CorridorPanel QCheckBox { color:#33465c; padding:2px 0; spacing:9px; }"
        "#CorridorPanel QPushButton { color:#126eaa; background:#e9f3fb; border:1px solid #bcd9ed;"
        "border-radius:7px; padding:10px; font-weight:600; }"
        "#CorridorPanel QPushButton:hover { background:#d8ecfa; }");
    auto* outer = new QVBoxLayout(this);
    outer->setContentsMargins(0, 0, 0, 0);
    auto* scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    auto* content = new QWidget;
    scroll->setWidget(content);
    outer->addWidget(scroll);
    auto* layout = new QVBoxLayout(content);
    layout->setContentsMargins(14, 20, 14, 18);
    layout->setSpacing(8);
    layout->addWidget(label("GCOPTER  /  三走廊对照", 10, "#71839a"));
    layout->addWidget(label("H3 · W · FIRI", 20, "#172b43", true));
    layout->addWidget(label("同一地图、起终点与搜索路径", 10, "#71839a"));
    phase_ = label("正在连接地图…", 12, "#287eac", true);
    phase_->setWordWrap(true);
    layout->addWidget(phase_);

    auto* card = new QFrame;
    card->setObjectName("card");
    auto* metrics = new QVBoxLayout(card);
    metrics->setContentsMargins(10, 12, 10, 12);
    metrics->setSpacing(10);
    metrics->addWidget(label("生成耗时（ms）", 10, "#71839a"));
    auto* times = new QGridLayout;
    times->setHorizontalSpacing(2);
    const auto addTime = [times](int column, const QString& title, const char* color) {
        auto* value = label("—", 13, color, true);
        times->setColumnStretch(column, 1);
        times->addWidget(label(title, 10, color), 0, column, Qt::AlignCenter);
        times->addWidget(value, 1, column, Qt::AlignCenter);
        return value;
    };
    duration_ = addTime(0, "H3", "#b31f33");
    w_duration_ = addTime(1, "W 并集", "#118a63");
    firi_duration_ = addTime(2, "FIRI", "#126eaa");
    metrics->addLayout(times);
    auto* detail = new QGridLayout;
    detail->setHorizontalSpacing(18);
    detail->setVerticalSpacing(7);
    search_ = label("—", 11, "#243449", true);
    length_ = label("—", 11, "#243449", true);
    radius_ = label("—", 11, "#243449", true);
    detail->addWidget(label("路径搜索", 10, "#71839a"), 0, 0);
    detail->addWidget(search_, 0, 1);
    detail->addWidget(label("路径长度", 10, "#71839a"), 1, 0);
    detail->addWidget(length_, 1, 1);
    detail->addWidget(label("H3 最小半轴", 10, "#71839a"), 2, 0);
    detail->addWidget(radius_, 2, 1);
    metrics->addLayout(detail);
    layout->addWidget(card);

    layout->addWidget(label("显示图层", 11, "#71839a", true));
    addLayer(layout, "H3 走廊", "Corridor surface", "#f03d40");
    addLayer(layout, "W 光滑并集", "Smooth union corridor", "#1aa87a");
    addLayer(layout, "FIRI 凸多面体", "FIRI corridor", "#147acc");
    addLayer(layout, "H3 稀疏截面", "Cross sections", "#b31f33");
    addLayer(layout, "H3 中心线", "Centerline", "#8b192a");
    addLayer(layout, "W 初始样条（3 阶）", "Smooth union spline 3", "#0096c7");
    addLayer(layout, "W 初始样条（5 阶）", "Smooth union spline 5", "#0c6b4b");
    addLayer(layout, "W 初始样条（7 阶）", "Smooth union spline 7", "#8a2be2");
    addLayer(layout, "搜索路径", "Seed path", "#d69535");
    addLayer(layout, "障碍物表面", "Environment", "#9eafc0");
    auto* opacity_row = new QHBoxLayout;
    opacity_row->addWidget(label("障碍物透明度", 10, "#71839a"));
    opacity_value_ = label("84%", 10, "#287eac", true);
    opacity_row->addStretch();
    opacity_row->addWidget(opacity_value_);
    layout->addLayout(opacity_row);
    transparency_ = new QSlider(Qt::Horizontal);
    transparency_->setRange(0, 100);
    transparency_->setValue(84);
    transparency_->setToolTip("向右拖动，让障碍物更透明");
    layout->addWidget(transparency_);
    connect(transparency_, &QSlider::valueChanged, this, [this](int value) {
      opacity_value_->setText(QString::number(value) + "%");
      applyOpacity();
    });
    auto* instructions = label("使用顶部 2D Goal Pose\n① 点选起点  ② 点选终点\n再次点选可开始一条新路径", 10, "#71839a");
    instructions->setWordWrap(true);
    layout->addWidget(instructions);
    reset_button_ = new QPushButton("重新选点");
    reset_button_->setEnabled(false);
    layout->addWidget(reset_button_);
    connect(reset_button_, &QPushButton::clicked, this, [this] {
        if (reset_ && displayGroup()) {
            reset_->publish(std_msgs::msg::Empty());
        }
    });
    layout->addStretch();
  }

  void save(rviz_common::Config config) const override {
    Panel::save(config);
    config.mapSetValue("Obstacle Transparency", transparency_->value());
  }
  void load(const rviz_common::Config& config) override {
    Panel::load(config);
    int value = 84;
    config.mapGetInt("Obstacle Transparency", &value);
    const QSignalBlocker blocker(transparency_);
    transparency_->setValue(value);
    opacity_value_->setText(QString::number(transparency_->value()) + "%");
  }

  void onInitialize() override {
    reset_button_->setEnabled(false);
    auto* context = getDisplayContext();
    if (!context) {
        return;
    }
    const auto abstraction = context->getRosNodeAbstraction().lock();
    if (!abstraction) {
        return;
    }
    const auto node = abstraction->get_raw_node();
    if (!node) {
        return;
    }
    const auto qos = rclcpp::QoS(1).reliable().transient_local();
    reset_ = node->create_publisher<std_msgs::msg::Empty>("/direct_demo/reset", 1);
    QTimer::singleShot(0, this, [this] {
        applyOpacity();
        for (const auto& [name, toggle] : layers_) {
            if (auto* layer = findLayer(name)) {
                const QSignalBlocker block(toggle);
                toggle->setChecked(layer->isEnabled());
            }
        }
        reset_button_->setEnabled(reset_ && displayGroup());
    });
    status_ = node->create_subscription<std_msgs::msg::String>(
        "/direct_demo/status", qos, [this](std_msgs::msg::String::ConstSharedPtr m) {
          const auto report = QJsonDocument::fromJson(QByteArray::fromStdString(m->data)).object();
          QMetaObject::invokeMethod(this, [this, report] { showStatus(report); }, Qt::QueuedConnection);
        });
    // Optional visual QA export. Capture Ogre directly; desktop screenshots
    // of XWayland OpenGL windows may otherwise contain a black render area.
    const QString preview = qEnvironmentVariable("GCOPTER_RVIZ_PREVIEW");
    if (!preview.isEmpty()) {
        QTimer::singleShot(3500, this, [this, preview] {
            auto* context = getDisplayContext();
            auto* manager = context ? context->getViewManager() : nullptr;
            auto* panel = manager ? manager->getRenderPanel() : nullptr;
            if (!panel || !panel->getRenderWindow()) {
                return;
            }
            panel->getRenderWindow()->captureScreenShot((preview + ".scene.png").toStdString());
            QPixmap snapshot = window()->grab();
            QPainter painter(&snapshot);
            painter.drawPixmap(QRect(panel->mapTo(window(), QPoint()), panel->size()),
                               QPixmap(preview + ".scene.png"));
            painter.end();
            snapshot.save(preview);
        });
    }
  }

 private:
  /**
   * @brief 初始化前或 ROS 节点失效时不访问显示树。
   * @return 可用的根显示组，不可用时返回空指针。
   */
  rviz_common::DisplayGroup* displayGroup() const {
    if (!reset_) {
        return nullptr;
    }
    auto* context = getDisplayContext();
    if (!context || !context->getRosNodeAbstraction().lock()) {
        return nullptr;
    }
    return context->getRootDisplayGroup();
  }

  /**
   * @brief 在当前显示树中按名称查找图层，跳过尚未创建的显示对象。
   * @param name RViz 图层名称。
   * @return 匹配图层，不存在时返回空指针。
   */
  rviz_common::Display* findLayer(const QString& name) const {
    auto* group = displayGroup();
    if (!group) {
        return nullptr;
    }
    for (int index = 0; index < group->numDisplays(); ++index) {
        auto* layer = group->getDisplayAt(index);
        if (layer && layer->getName() == name) {
            return layer;
        }
    }
    return nullptr;
  }

  void applyOpacity() {
    if (auto* layer = findLayer("Environment")) {
        if (auto* opacity = layer->subProp("Opacity")) {
            opacity->setValue(1. - transparency_->value() / 100.);
        }
    }
  }
  static QLabel* label(const QString& text, int size, const char* color, bool bold = false) {
    auto* widget = new QLabel(text);
    QFont font = widget->font();
    font.setPointSize(size);
    font.setBold(bold);
    widget->setFont(font);
    widget->setStyleSheet(QString("color:%1;").arg(color));
    return widget;
  }
  void addLayer(QVBoxLayout* layout, const QString& title, const QString& display, const char* color) {
    auto* container = new QWidget;
    auto* row = new QHBoxLayout(container);
    row->setContentsMargins(0,0,0,0);
    auto* swatch = new QLabel;
    swatch->setFixedSize(9, 9);
    swatch->setStyleSheet(QString("background:%1; border-radius:4px;").arg(color));
    auto* toggle = new QCheckBox(title);
    toggle->setChecked(true);
    layers_.push_back({display,toggle});
    row->addWidget(swatch);
    row->addWidget(toggle);
    layout->addWidget(container);
    connect(toggle, &QCheckBox::toggled, this, [this, display](bool enabled) {
        if (auto* layer = findLayer(display)) {
            layer->setEnabled(enabled);
        }
    });
  }
  /** @brief 单次状态快照同时刷新三列，未开始或失败的算法不沿用上一条路径的计时。 */
  void showStatus(const QJsonObject& report) {
    const QString text = report["status"].toString();
    const bool h3_ready = text == "PASS";
    const bool w_ready = report["w_ready"].toBool();
    const bool firi_ready = report["firi_ready"].toBool();
    const int ready = h3_ready + w_ready + firi_ready;
    QString caption, color = "#287eac";
    if (text == "WAITING_FOR_MAP") caption = "正在加载地图…";
    else if (text == "WAITING_FOR_START") caption = "① 请选择起点";
    else if (text == "WAITING_FOR_GOAL") caption = "② 请选择终点";
    else if (text == "SEARCHING") caption = "正在搜索路径…";
    else if (text == "GENERATING") caption = "正在构造三条走廊…";
    else if (ready == 3) {
        caption = "✓ 三条走廊已生成";
        color = "#188765";
    } else if (ready > 0) {
        caption = QString("已生成 %1 / 3 条走廊").arg(ready);
        color = "#b66c27";
    } else if (text == "INVALID_POINT") {
        caption = "请在有足够净空的位置另选一点";
        color = "#b66c27";
    } else {
        caption = "走廊未生成，请重新选点";
        color = "#ba5347";
    }
    phase_->setText(caption);
    phase_->setStyleSheet("color:" + color + ";");
    phase_->setToolTip(report.contains("w_status") ? QString("H3: %1\nW: %2\nFIRI: %3").arg(
        text, report["w_status"].toString(), report["firi_status"].toString()) : text);
    const auto value = [&report](const QString& key, bool available, int digits, const QString& unit = {}) {
        return available && report[key].isDouble()
                   ? QString::number(report[key].toDouble(), 'f', digits) + unit : QString("—");
    };
    duration_->setText(value("corridor_ms", h3_ready, 1));
    w_duration_->setText(value("w_ms", w_ready, 1));
    firi_duration_->setText(value("firi_ms", firi_ready, 1));
    search_->setText(value("search_ms", true, 0, " ms"));
    length_->setText(value("seed_length", true, 1, " m"));
    radius_->setText(value("min_axis", h3_ready, 2, " m"));
  }
  std::vector<std::pair<QString,QCheckBox*>> layers_;
  QLabel *w_duration_, *firi_duration_;
  QLabel *phase_, *duration_, *search_, *length_, *radius_, *opacity_value_;
  QSlider* transparency_;
  QPushButton* reset_button_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr status_;
  rclcpp::Publisher<std_msgs::msg::Empty>::SharedPtr reset_;
};
}  // namespace gcopter
PLUGINLIB_EXPORT_CLASS(gcopter::CorridorPanel, rviz_common::Panel)
