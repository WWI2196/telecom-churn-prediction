"use client"

import { AppLayout } from "@/components/layout/app-layout"
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select"
import { Separator } from "@/components/ui/separator"
import { Badge } from "@/components/ui/badge"
import { Server, Database, Bell, Shield, RefreshCw } from "lucide-react"
import { API_BASE_URL } from "@/lib/api"

export default function SettingsPage() {
  return (
    <AppLayout
      title="Settings"
      description="Configure system settings and preferences"
    >
      <div className="grid gap-6 lg:grid-cols-2">
        {/* API Configuration */}
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Server className="size-5" />
              API Configuration
            </CardTitle>
            <CardDescription>
              Configure the prediction API endpoint
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-2">
              <Label htmlFor="apiUrl">API URL</Label>
              <Input
                id="apiUrl"
                defaultValue={API_BASE_URL}
                placeholder={API_BASE_URL}
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="timeout">Request Timeout (seconds)</Label>
              <Input id="timeout" type="number" defaultValue="30" />
            </div>
            <div className="flex items-center justify-between rounded-lg border p-3">
              <div>
                <p className="font-medium">API Status</p>
                <p className="text-sm text-muted-foreground">
                  Check connection to prediction service
                </p>
              </div>
              <Badge className="bg-green-500 text-white">Connected</Badge>
            </div>
            <Button className="w-full">
              <RefreshCw className="mr-2 size-4" />
              Test Connection
            </Button>
          </CardContent>
        </Card>

        {/* Model Settings */}
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Database className="size-5" />
              Model Settings
            </CardTitle>
            <CardDescription>
              Configure the active prediction model
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-2">
              <Label>Active Model</Label>
              <Select defaultValue="logistic">
                <SelectTrigger>
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="logistic">Logistic Regression (Best)</SelectItem>
                  <SelectItem value="xgboost">XGBoost</SelectItem>
                  <SelectItem value="lightgbm">LightGBM</SelectItem>
                  <SelectItem value="catboost">CatBoost</SelectItem>
                  <SelectItem value="gradient">Gradient Boosting</SelectItem>
                </SelectContent>
              </Select>
            </div>
            <div className="space-y-2">
              <Label>Prediction Threshold</Label>
              <Input type="number" defaultValue="0.5" step="0.1" min="0" max="1" />
              <p className="text-xs text-muted-foreground">
                Probability threshold for churn classification
              </p>
            </div>
            <Separator />
            <div className="space-y-2">
              <Label>Model Version</Label>
              <div className="flex items-center justify-between">
                <span className="text-sm text-muted-foreground">v1.0.0</span>
                <Badge variant="outline">Latest</Badge>
              </div>
            </div>
            <div className="space-y-2">
              <Label>Last Updated</Label>
              <p className="text-sm text-muted-foreground">2024-01-15 14:30:00</p>
            </div>
          </CardContent>
        </Card>

        {/* Notification Settings */}
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Bell className="size-5" />
              Notifications
            </CardTitle>
            <CardDescription>
              Configure alert and notification preferences
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="flex items-center justify-between rounded-lg border p-3">
              <div>
                <p className="font-medium">High Risk Alerts</p>
                <p className="text-sm text-muted-foreground">
                  Get notified for high-risk predictions
                </p>
              </div>
              <Badge>Enabled</Badge>
            </div>
            <div className="flex items-center justify-between rounded-lg border p-3">
              <div>
                <p className="font-medium">Daily Reports</p>
                <p className="text-sm text-muted-foreground">
                  Receive daily prediction summaries
                </p>
              </div>
              <Badge variant="outline">Disabled</Badge>
            </div>
            <div className="flex items-center justify-between rounded-lg border p-3">
              <div>
                <p className="font-medium">Model Updates</p>
                <p className="text-sm text-muted-foreground">
                  Notify when model is retrained
                </p>
              </div>
              <Badge>Enabled</Badge>
            </div>
          </CardContent>
        </Card>

        {/* Security Settings */}
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Shield className="size-5" />
              Security
            </CardTitle>
            <CardDescription>
              Security and access configuration
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-2">
              <Label>API Key</Label>
              <div className="flex gap-2">
                <Input type="password" defaultValue="sk-xxxxxxxxxxxxx" />
                <Button variant="outline">Regenerate</Button>
              </div>
            </div>
            <Separator />
            <div className="flex items-center justify-between rounded-lg border p-3">
              <div>
                <p className="font-medium">Rate Limiting</p>
                <p className="text-sm text-muted-foreground">
                  Max 100 requests per minute
                </p>
              </div>
              <Badge>Active</Badge>
            </div>
            <div className="flex items-center justify-between rounded-lg border p-3">
              <div>
                <p className="font-medium">SSL/TLS</p>
                <p className="text-sm text-muted-foreground">
                  Encrypted connections
                </p>
              </div>
              <Badge className="bg-green-500 text-white">Secure</Badge>
            </div>
          </CardContent>
        </Card>
      </div>

      <div className="mt-6 flex justify-end gap-2">
        <Button variant="outline">Reset to Defaults</Button>
        <Button>Save Changes</Button>
      </div>
    </AppLayout>
  )
}
