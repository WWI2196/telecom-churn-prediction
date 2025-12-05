"use client"

import {
  Users,
  UserX,
  TrendingUp,
  Activity,
  ArrowUpRight,
  ArrowDownRight,
} from "lucide-react"
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { Progress } from "@/components/ui/progress"
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs"
import { AppLayout } from "@/components/layout/app-layout"
import {
  AreaChart,
  Area,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  Legend,
  PieChart,
  Pie,
  Cell,
} from "recharts"

const monthlyData = [
  { month: "Jan", churn: 145, retained: 1200 },
  { month: "Feb", churn: 132, retained: 1180 },
  { month: "Mar", churn: 168, retained: 1150 },
  { month: "Apr", churn: 142, retained: 1220 },
  { month: "May", churn: 125, retained: 1280 },
  { month: "Jun", churn: 118, retained: 1320 },
]

const churnByReason = [
  { name: "Price", value: 35, color: "#ef4444" },
  { name: "Service", value: 25, color: "#f97316" },
  { name: "Competition", value: 20, color: "#eab308" },
  { name: "Moving", value: 12, color: "#22c55e" },
  { name: "Other", value: 8, color: "#3b82f6" },
]

const riskDistribution = [
  { risk: "Low", count: 4520, percentage: 64 },
  { risk: "Medium", count: 1680, percentage: 24 },
  { risk: "High", count: 840, percentage: 12 },
]

const recentPredictions = [
  { id: "CUS-001", name: "John Smith", risk: "High", probability: 0.85, contract: "Month-to-month" },
  { id: "CUS-002", name: "Sarah Johnson", risk: "Low", probability: 0.12, contract: "Two year" },
  { id: "CUS-003", name: "Michael Brown", risk: "Medium", probability: 0.45, contract: "One year" },
  { id: "CUS-004", name: "Emily Davis", risk: "High", probability: 0.78, contract: "Month-to-month" },
  { id: "CUS-005", name: "David Wilson", risk: "Low", probability: 0.08, contract: "Two year" },
]

export default function Dashboard() {
  return (
    <AppLayout
      title="Dashboard"
      description="Overview of customer churn predictions and analytics"
    >
      <Tabs defaultValue="overview" className="space-y-4">
        <TabsList>
          <TabsTrigger value="overview">Overview</TabsTrigger>
          <TabsTrigger value="analytics">Analytics</TabsTrigger>
        </TabsList>

        <TabsContent value="overview" className="space-y-4">
          {/* Stats Cards */}
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">
                  Total Customers
                </CardTitle>
                <Users className="size-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">7,040</div>
                <div className="flex items-center text-xs text-muted-foreground">
                  <ArrowUpRight className="mr-1 size-3 text-green-500" />
                  <span className="text-green-500">+2.5%</span>
                  <span className="ml-1">from last month</span>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">
                  At-Risk Customers
                </CardTitle>
                <UserX className="size-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">1,869</div>
                <div className="flex items-center text-xs text-muted-foreground">
                  <ArrowDownRight className="mr-1 size-3 text-red-500" />
                  <span className="text-red-500">+8.2%</span>
                  <span className="ml-1">from last month</span>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">Churn Rate</CardTitle>
                <TrendingUp className="size-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">26.5%</div>
                <div className="flex items-center text-xs text-muted-foreground">
                  <ArrowDownRight className="mr-1 size-3 text-green-500" />
                  <span className="text-green-500">-1.2%</span>
                  <span className="ml-1">from last month</span>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium">
                  Model Accuracy
                </CardTitle>
                <Activity className="size-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold">84.5%</div>
                <div className="flex items-center text-xs text-muted-foreground">
                  <span>ROC-AUC Score</span>
                </div>
              </CardContent>
            </Card>
          </div>

          {/* Charts Row */}
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-7">
            <Card className="lg:col-span-4">
              <CardHeader>
                <CardTitle>Churn Trend</CardTitle>
                <CardDescription>
                  Monthly churn vs retained customers
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div className="h-[300px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={monthlyData}>
                      <defs>
                        <linearGradient
                          id="colorRetained"
                          x1="0"
                          y1="0"
                          x2="0"
                          y2="1"
                        >
                          <stop
                            offset="5%"
                            stopColor="#22c55e"
                            stopOpacity={0.3}
                          />
                          <stop
                            offset="95%"
                            stopColor="#22c55e"
                            stopOpacity={0}
                          />
                        </linearGradient>
                        <linearGradient
                          id="colorChurn"
                          x1="0"
                          y1="0"
                          x2="0"
                          y2="1"
                        >
                          <stop
                            offset="5%"
                            stopColor="#ef4444"
                            stopOpacity={0.3}
                          />
                          <stop
                            offset="95%"
                            stopColor="#ef4444"
                            stopOpacity={0}
                          />
                        </linearGradient>
                      </defs>
                      <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                      <XAxis dataKey="month" className="text-xs" />
                      <YAxis className="text-xs" />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "hsl(var(--card))",
                          border: "1px solid hsl(var(--border))",
                          borderRadius: "8px",
                        }}
                      />
                      <Legend />
                      <Area
                        type="monotone"
                        dataKey="retained"
                        stroke="#22c55e"
                        fillOpacity={1}
                        fill="url(#colorRetained)"
                        name="Retained"
                      />
                      <Area
                        type="monotone"
                        dataKey="churn"
                        stroke="#ef4444"
                        fillOpacity={1}
                        fill="url(#colorChurn)"
                        name="Churned"
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>

            <Card className="lg:col-span-3">
              <CardHeader>
                <CardTitle>Churn by Reason</CardTitle>
                <CardDescription>Primary reasons for customer churn</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="h-[300px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie
                        data={churnByReason}
                        cx="50%"
                        cy="50%"
                        innerRadius={60}
                        outerRadius={100}
                        paddingAngle={2}
                        dataKey="value"
                      >
                        {churnByReason.map((entry, index) => (
                          <Cell key={`cell-${index}`} fill={entry.color} />
                        ))}
                      </Pie>
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "hsl(var(--card))",
                          border: "1px solid hsl(var(--border))",
                          borderRadius: "8px",
                        }}
                        formatter={(value) => [`${value}%`, "Percentage"]}
                      />
                      <Legend />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>
          </div>

          {/* Risk Distribution & Recent Predictions */}
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-7">
            <Card className="lg:col-span-3">
              <CardHeader>
                <CardTitle>Risk Distribution</CardTitle>
                <CardDescription>Customer distribution by risk level</CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                {riskDistribution.map((item) => (
                  <div key={item.risk} className="space-y-2">
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2">
                        <Badge
                          variant={
                            item.risk === "High"
                              ? "destructive"
                              : item.risk === "Medium"
                              ? "warning"
                              : "success"
                          }
                        >
                          {item.risk}
                        </Badge>
                        <span className="text-sm text-muted-foreground">
                          {item.count.toLocaleString()} customers
                        </span>
                      </div>
                      <span className="text-sm font-medium">{item.percentage}%</span>
                    </div>
                    <Progress
                      value={item.percentage}
                      className={
                        item.risk === "High"
                          ? "[&>div]:bg-red-500"
                          : item.risk === "Medium"
                          ? "[&>div]:bg-yellow-500"
                          : "[&>div]:bg-green-500"
                      }
                    />
                  </div>
                ))}
              </CardContent>
            </Card>

            <Card className="lg:col-span-4">
              <CardHeader>
                <CardTitle>Recent Predictions</CardTitle>
                <CardDescription>Latest customer churn predictions</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="space-y-4">
                  {recentPredictions.map((customer) => (
                    <div
                      key={customer.id}
                      className="flex items-center justify-between rounded-lg border p-3"
                    >
                      <div className="flex items-center gap-3">
                        <div className="flex size-10 items-center justify-center rounded-full bg-muted">
                          {customer.name.charAt(0)}
                        </div>
                        <div>
                          <p className="font-medium">{customer.name}</p>
                          <p className="text-xs text-muted-foreground">
                            {customer.id} · {customer.contract}
                          </p>
                        </div>
                      </div>
                      <div className="flex items-center gap-2">
                        <Badge
                          variant={
                            customer.risk === "High"
                              ? "destructive"
                              : customer.risk === "Medium"
                              ? "warning"
                              : "success"
                          }
                        >
                          {(customer.probability * 100).toFixed(0)}%
                        </Badge>
                      </div>
                    </div>
                  ))}
                </div>
              </CardContent>
            </Card>
          </div>
        </TabsContent>

        <TabsContent value="analytics" className="space-y-4">
          <div className="grid gap-4 md:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle>Monthly Churn Analysis</CardTitle>
                <CardDescription>Comparison of churned customers by month</CardDescription>
              </CardHeader>
              <CardContent>
                <div className="h-[350px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={monthlyData}>
                      <CartesianGrid strokeDasharray="3 3" className="stroke-muted" />
                      <XAxis dataKey="month" className="text-xs" />
                      <YAxis className="text-xs" />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "hsl(var(--card))",
                          border: "1px solid hsl(var(--border))",
                          borderRadius: "8px",
                        }}
                      />
                      <Legend />
                      <Bar dataKey="churn" fill="#ef4444" name="Churned" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="retained" fill="#22c55e" name="Retained" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader>
                <CardTitle>Key Metrics</CardTitle>
                <CardDescription>Important performance indicators</CardDescription>
              </CardHeader>
              <CardContent className="space-y-6">
                <div className="space-y-2">
                  <div className="flex justify-between">
                    <span className="text-sm text-muted-foreground">Model Precision</span>
                    <span className="font-medium">82.3%</span>
                  </div>
                  <Progress value={82.3} />
                </div>
                <div className="space-y-2">
                  <div className="flex justify-between">
                    <span className="text-sm text-muted-foreground">Model Recall</span>
                    <span className="font-medium">78.9%</span>
                  </div>
                  <Progress value={78.9} />
                </div>
                <div className="space-y-2">
                  <div className="flex justify-between">
                    <span className="text-sm text-muted-foreground">F1 Score</span>
                    <span className="font-medium">80.5%</span>
                  </div>
                  <Progress value={80.5} />
                </div>
                <div className="space-y-2">
                  <div className="flex justify-between">
                    <span className="text-sm text-muted-foreground">ROC-AUC</span>
                    <span className="font-medium">84.5%</span>
                  </div>
                  <Progress value={84.5} />
                </div>
              </CardContent>
            </Card>
          </div>
        </TabsContent>
      </Tabs>
    </AppLayout>
  )
}
